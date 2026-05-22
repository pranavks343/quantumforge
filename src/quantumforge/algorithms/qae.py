"""
Quantum Amplitude Estimation (QAE) — Iterative variant.

Implements the Brassard et al. (2002) amplitude estimation framework with
the Grinko-style iterative sampling structure.

Two estimators are provided:
  • iterative_qae       — single-k MLE on k=0 (classical Monte Carlo baseline)
  • iterative_qae_mlae  — Grinko MLAE across multiple k (quadratic speedup)

Core idea
---------
Given an operator A such that
    A|0⟩ = cos(θ)|0⟩ + sin(θ)|1⟩_good_marker
the "good" probability is  a = sin²(θ).

Applying the Grover-like operator Q = A · S_0 · A† · S_χ  k times after A
gives the state whose flag-qubit measurement probability is
    P(flag = 1) = sin²((2k + 1) θ).

Classical post-processing inverts this relation to estimate θ (and hence a).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize_scalar

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler


# ---------------------------------------------------------------------------
# 1. The A operator — toy 1-qubit Bernoulli problem
# ---------------------------------------------------------------------------
def make_bernoulli_A(theta: float) -> QuantumCircuit:
    """
    Build the toy A circuit on a single flag qubit such that
        A|0⟩ = cos(θ)|0⟩ + sin(θ)|1⟩,
    so the "good" probability is a = sin²(θ).

    RY(2θ) gives exactly this cos/sin split because
        RY(φ)|0⟩ = cos(φ/2)|0⟩ + sin(φ/2)|1⟩.
    """
    qc = QuantumCircuit(1, name="A")
    qc.ry(2.0 * theta, 0)
    return qc


# ---------------------------------------------------------------------------
# 2. The Grover-like operator Q = A · S_0 · A† · S_χ
# ---------------------------------------------------------------------------
def make_grover_operator_Q(A: QuantumCircuit) -> QuantumCircuit:
    """
    Construct Q = A · S_0 · A† · S_χ.

    Pieces (for the 1-qubit Bernoulli case):
      • S_χ  — flips the phase of |good⟩ = |1⟩  →  Z on the flag qubit.
      • A†   — inverse of A.
      • S_0  — flips the phase of |0⟩  →  X · Z · X  on the flag qubit.
      • A    — the original state-preparation operator.

    Circuit-order note:
        Qiskit appends gates left-to-right, but they act on the state
        right-to-left.  To realize the *operator* product
            Q = A · S_0 · A† · S_χ
        we therefore append in the order S_χ → A† → S_0 → A.
    """
    n = A.num_qubits
    Q = QuantumCircuit(n, name="Q")

    # S_χ : phase-flip on |good⟩ = |1⟩  (acts first on the state)
    Q.z(0)

    # A†
    Q.compose(A.inverse(), inplace=True)

    # S_0 : phase-flip on |0⟩  →  X Z X
    Q.x(0)
    Q.z(0)
    Q.x(0)

    # A
    Q.compose(A, inplace=True)

    return Q


# ---------------------------------------------------------------------------
# Helper: build the circuit  A · Q^k  with a measurement on the flag qubit
# ---------------------------------------------------------------------------
def _build_Ak_circuit(A: QuantumCircuit, Q: QuantumCircuit, k: int) -> QuantumCircuit:
    """
    Build the circuit that prepares  Q^k · A |0⟩  and measures the flag qubit.

    (Operator order: A applied first, then Q applied k times.
     In Qiskit append-order this is A, then Q repeated k times.)
    """
    n = A.num_qubits
    qc = QuantumCircuit(n, 1, name=f"A_Qk_k{k}")

    qc.compose(A, inplace=True)
    for _ in range(k):
        qc.compose(Q, inplace=True)

    qc.measure(0, 0)  # flag qubit is qubit 0
    return qc


# ---------------------------------------------------------------------------
# Helper: run a circuit through the core sampler and return raw (ones, zeros)
# ---------------------------------------------------------------------------
def _measure_ones_zeros(qc: QuantumCircuit, backend: Backend, shots: int) -> tuple[int, int]:
    """
    Run via the core sampler and return raw (ones, zeros) counts.

    Single classical bit: result.counts keys are exactly "0" or "1".
    For multi-qubit problems the flag bit lives at a specific index
    and that case will need explicit bit-position handling.
    """
    result = run_sampler(qc, backend, shots=shots)
    counts = result.counts
    ones = counts.get("1", 0)
    zeros = counts.get("0", 0)
    return ones, zeros


def _measure_p_good(qc: QuantumCircuit, backend: Backend, shots: int) -> float:
    """Empirical probability of the flag qubit being |1⟩."""
    ones, zeros = _measure_ones_zeros(qc, backend, shots)
    return ones / (ones + zeros)


# ---------------------------------------------------------------------------
# 3a. Iterative QAE  (single-k MLE estimator — Brassard et al. 2002 style)
# ---------------------------------------------------------------------------
def iterative_qae(
    A: QuantumCircuit,
    n_iterations: int,
    shots: int,
    backend: Backend,
) -> float:
    """
    Estimate a = sin²(θ) using the iterative QAE machinery.

    First-pass estimator: arcsin(√P) on k=0 only.
    Mathematically identical to classical Monte Carlo on A alone —
    validates the pipeline before MLAE is plugged in below.
    """
    Q = make_grover_operator_Q(A)

    probs: dict[int, float] = {}
    for k in range(n_iterations + 1):
        qc_k = _build_Ak_circuit(A, Q, k)
        probs[k] = _measure_p_good(qc_k, backend, shots)

    p0 = probs[0]
    p0 = min(max(p0, 0.0), 1.0)
    theta_est = np.arcsin(np.sqrt(p0))
    a_est = np.sin(theta_est) ** 2
    return float(a_est)


# ---------------------------------------------------------------------------
# 3b. MLAE — Maximum Likelihood Amplitude Estimation (Grinko et al.)
# ---------------------------------------------------------------------------
def _log_likelihood(
    theta: float,
    k_values: list[int],
    ones: list[int],
    zeros: list[int],
) -> float:
    """
    Negative log-likelihood at angle θ given (ones_k, zeros_k) per k.

    Model for each k:
        P(flag = 1 | θ, k) = sin²((2k+1) θ)
        P(flag = 0 | θ, k) = cos²((2k+1) θ) = 1 - P(1)

    Joint log-likelihood (independent shots, independent k circuits):
        log L(θ) = Σ_k [ ones_k · log(p_k)  +  zeros_k · log(1 - p_k) ]

    We return the NEGATIVE log-likelihood so scipy.minimize_scalar
    (which minimizes) finds the MLE θ.

    Numerical safety
    ----------------
    Clip p_k to [eps, 1-eps] before taking logs. Without this, any k where
    sin²((2k+1) θ) underflows to 0 (or saturates to 1) gives log(0) = -inf,
    which poisons the whole sum. eps = 1e-12 is well below any realistic
    finite-shot signal and well above float64 underflow.
    """
    eps = 1e-12
    angles = (2 * np.asarray(k_values) + 1) * theta
    p = np.sin(angles) ** 2
    p = np.clip(p, eps, 1.0 - eps)

    ones_arr = np.asarray(ones)
    zeros_arr = np.asarray(zeros)
    log_L = np.sum(ones_arr * np.log(p) + zeros_arr * np.log(1.0 - p))

    return -float(log_L)


def iterative_qae_mlae(
    A: QuantumCircuit,
    k_values: list[int],
    shots_per_k: int,
    backend: Backend,
) -> float:
    """
    MLAE estimator across multiple k values (Grinko-style).

    Steps
    -----
    1. For each k in k_values, build A · Q^k, run the sampler, record
       (ones_k, zeros_k).
    2. Build the joint likelihood L(θ) = Π_k Binomial(ones_k; shots_per_k, p_k)
       with p_k = sin²((2k+1) θ).
    3. Maximize L (equivalently, minimize -log L) over θ ∈ (0, π/2)
       using Brent's bounded method — 1D, gradient-free, smooth objective.
    4. Return a = sin²(θ_MLE).

    Why this gives the speedup
    --------------------------
    Each higher k samples a sinusoid of higher frequency in θ.
    A small change in θ produces a large change in P(1 | θ, k) when k is
    large, so high-k circuits carry more information per shot. The
    likelihood fuses information across all k consistently — that's where
    the 1/N (Heisenberg-limited) convergence comes from.
    """
    Q = make_grover_operator_Q(A)

    ones_list: list[int] = []
    zeros_list: list[int] = []
    for k in k_values:
        qc_k = _build_Ak_circuit(A, Q, k)
        ones_k, zeros_k = _measure_ones_zeros(qc_k, backend, shots_per_k)
        ones_list.append(ones_k)
        zeros_list.append(zeros_k)

    # Bounded 1D optimization on (0, π/2). Brent's method, gradient-free.
    # The eps margin keeps us strictly inside the open interval so the
    # clipped log-likelihood stays smooth and finite at the boundary.
    result = minimize_scalar(
        _log_likelihood,
        args=(k_values, ones_list, zeros_list),
        bounds=(1e-6, np.pi / 2 - 1e-6),
        method="bounded",
    )

    theta_optimal = result.x
    a_estimate = np.sin(theta_optimal) ** 2
    return float(a_estimate)


# ---------------------------------------------------------------------------
# 4. Verification helpers
# ---------------------------------------------------------------------------
def verify_qae(theta_true: float, shots: int = 4096) -> tuple[float, float]:
    """
    Sanity-check the pipeline: run iterative_qae at n_iterations = 0
    (pure classical Monte Carlo through QAE machinery) and compare
    against the analytic value a = sin²(θ_true).
    """
    A = make_bernoulli_A(theta_true)
    backend = Backend.get("statevector")

    estimated_a = iterative_qae(A, n_iterations=0, shots=shots, backend=backend)
    true_a = float(np.sin(theta_true) ** 2)
    return estimated_a, true_a


def verify_qae_mlae(
    theta_true: float,
    k_values: list[int] | None = None,
    shots_per_k: int = 1024,
) -> tuple[float, float]:
    """
    Sanity-check the MLAE pipeline against the analytic a = sin²(θ_true).

    Default k schedule is exponential (k = 0, 1, 2, 4, 8, 16), which is
    the Grinko-recommended schedule: each higher k probes finer features
    of the likelihood without redundant low-frequency samples.
    """
    if k_values is None:
        k_values = [0, 1, 2, 4, 8, 16]

    A = make_bernoulli_A(theta_true)
    backend = Backend.get("statevector")

    estimated_a = iterative_qae_mlae(
        A, k_values=k_values, shots_per_k=shots_per_k, backend=backend
    )
    true_a = float(np.sin(theta_true) ** 2)
    return estimated_a, true_a