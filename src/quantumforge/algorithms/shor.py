"""
Shor's algorithm for factoring N=15 with a=7.

Work register: 4 qubits encoding x ∈ {0,...,15} (qubit 0 = LSB).
U|x⟩ = |7x mod 15⟩. Period r=4 since 7^4 ≡ 1 (mod 15).

QPE on U with eigenstate-superposition |1⟩ yields phase s/4 for random s ∈ {0,1,2,3}.
Continued fractions on the measured phase recovers r, then gcd(7^(r/2) ± 1, 15) = {3, 5}.
"""

import math
from fractions import Fraction

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler
from quantumforge.algorithms.qft import build_inverse_qft_circuit


def controlled_mult_by_7_mod_15(power: int) -> QuantumCircuit:
    """
    4-qubit circuit implementing U^power where U|x⟩ = |7x mod 15⟩.

    Gate sequence (Qiskit textbook): swap(0,1) swap(1,2) swap(2,3), then X on all 4.
    Returned uncontrolled; build_shor_circuit wraps with .control(1).
    """
    # 7^4 ≡ 1 (mod 15), so U^4 = I — reduce so power=4,8,... collapses to identity.
    qc = QuantumCircuit(4, name=f"7^{power} mod 15")
    for _ in range(power % 4):
        qc.swap(0, 1)
        qc.swap(1, 2)
        qc.swap(2, 3)
        for q in range(4):
            qc.x(q)
    return qc


def build_shor_circuit(n_count: int) -> QuantumCircuit:
    """QPE for U = ×7 mod 15: n_count ancillas + 4 work qubits prepared in |1⟩."""
    anc = QuantumRegister(n_count, name="anc")
    work = QuantumRegister(4, name="work")
    creg = ClassicalRegister(n_count, name="c")
    qc = QuantumCircuit(anc, work, creg)

    # |work⟩ = |0001⟩ = |1⟩
    qc.x(work[0])

    qc.h(anc)

    for k in range(n_count):
        u_pow = controlled_mult_by_7_mod_15(2 ** k)
        c_u = u_pow.to_gate().control(1)
        qc.append(c_u, [anc[k], *work])

    iqft = build_inverse_qft_circuit(n_count, do_swaps=False).to_gate(label="iQFT")
    qc.append(iqft, anc)

    qc.measure(anc, creg)
    return qc


def extract_period(measured_phase: float, max_denominator: int = 15) -> int:
    """Best rational approximation p/q with q ≤ max_denominator; return q."""
    return Fraction(measured_phase).limit_denominator(max_denominator).denominator


def factor_15_with_a_7(backend: Backend, n_count: int = 8) -> tuple[int, int]:
    """Run QPE → continued fractions → gcd. Retries on bad outcomes (odd r, a^(r/2) ≡ -1)."""
    N, a = 15, 7

    for _ in range(20):
        qc = build_shor_circuit(n_count)
        result = run_sampler(qc, backend, shots=4096)
        best = max(result.counts, key=result.counts.get)
        # Bitstring endianness matches build_inverse_qft_circuit(do_swaps=False) — see qpe.py.
        phase = int(best[::-1], 2) / (2 ** n_count)

        r = extract_period(phase, max_denominator=N)
        if r == 0 or r % 2 != 0:
            continue

        x = pow(a, r // 2, N)
        if x == N - 1:
            continue

        for delta in (-1, 1):
            g = math.gcd(x + delta, N)
            if 1 < g < N:
                return (g, N // g)

    raise RuntimeError("Failed to find factors of 15 after 20 attempts")
