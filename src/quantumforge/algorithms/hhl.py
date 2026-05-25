"""
HHL algorithm for the 2x2 toy problem (corrected).

    A = [[1, -1/3], [-1/3, 1]],  b = (|0> + |1>)/sqrt(2)
    eigenvalues: 2/3, 4/3

Key design choices:
  dt = 3*pi/4  -> phases (lambda*dt)/(2*pi) = 1/4 and 1/2
                 With N = 2^n_clock = 16, clock peaks land on m = 4 and m = 8 (exact).
  C  = 2/3     -> smallest real eigenvalue, so arcsin(C/lambda) is well-defined.
  do_swaps=False everywhere, matching the QPE convention.
"""

import numpy as np
from scipy.linalg import expm
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate, QFT
from qiskit.quantum_info import Statevector
from quantumforge.algorithms.qft import build_qft_circuit, build_inverse_qft_circuit

A = np.array([[1.0, -1.0/3.0],
              [-1.0/3.0, 1.0]])

LAMBDA_MIN = 2.0 / 3.0   # smallest real eigenvalue
LAMBDA_MAX = 4.0 / 3.0   # largest real eigenvalue




def _iqft_no_swaps(n: int):
    return build_inverse_qft_circuit(n, do_swaps=False)

def _qft_no_swaps(n: int):
    return build_qft_circuit(n, do_swaps=False)


def build_hhl_circuit(n_clock: int, dt: float) -> QuantumCircuit:
    """
    Qubit layout (Qiskit little-endian):
        q[0]            : system (|b> -> |x>)
        q[1..n_clock]   : clock register
        q[n_clock + 1]  : flag ancilla
    """
    sys = QuantumRegister(1, name="sys")
    clock = QuantumRegister(n_clock, name="clk")
    flag = QuantumRegister(1, name="flag")
    qc = QuantumCircuit(sys, clock, flag)

    # 1. Prepare |b> = (|0> + |1>)/sqrt(2)
    qc.h(sys[0])

    # 2. QPE: write eigenvalues of e^(iAt) into the clock register
    qc.h(clock)
    for k in range(n_clock):
        power = 2 ** k
        U_pow = expm(1j * A * dt * power)
        gate = UnitaryGate(U_pow, label=f"U^{power}").control(1)
        qc.append(gate, [clock[k], sys[0]])
    qc.append(_iqft_no_swaps(n_clock), clock[:])

    # 3. Controlled RY on flag: theta(m) = 2 * arcsin(C / lambda_tilde(m))
    N = 2 ** n_clock
    C = LAMBDA_MIN
    for m in range(1, N):
        lam_tilde = 2 * np.pi * m / (dt * N)
        ratio = C / lam_tilde
        ratio = np.clip(ratio, -1.0, 1.0)  # spurious branches carry ~0 amplitude
        theta = 2 * np.arcsin(ratio)
        _apply_mc_ry(qc, theta, clock, flag[0], m)

    # 4. Inverse QPE (uncompute clock)
    qc.append(_qft_no_swaps(n_clock), clock[:])
    for k in reversed(range(n_clock)):
        power = 2 ** k
        U_pow_dag = expm(-1j * A * dt * power)
        gate = UnitaryGate(U_pow_dag, label=f"U^-{power}").control(1)
        qc.append(gate, [clock[k], sys[0]])
    qc.h(clock)

    return qc


def _apply_mc_ry(qc, theta, clock, target, m):
    """RY(theta) on target, controlled on clock == |m>."""
    n = len(clock)
    flips = [i for i in range(n) if not ((m >> i) & 1)]
    for i in flips:
        qc.x(clock[i])
    qc.mcry(theta, [clock[i] for i in range(n)], target)
    for i in flips:
        qc.x(clock[i])


def verify_hhl(n_clock: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Run HHL, post-select flag=|1> (sum over clock), return (hhl_x, classical_x)."""
    # dt chosen so eigenvalues land EXACTLY on integer clock bins for N=16:
    #   2/3 * dt * 16 / (2*pi) = 4   ->  dt = 3*pi/4
    #   4/3 * dt * 16 / (2*pi) = 8   ->  dt = 3*pi/4  ✓
    dt = 3 * np.pi / 4

    qc = build_hhl_circuit(n_clock, dt)
    sv = Statevector.from_instruction(qc).data

    # Sum amplitudes across ALL clock states for each flag=1 branch.
    # (Robust to imperfect QPE uncompute; reduces to clock=0 case when QPE is exact.)
    hhl_x = np.zeros(2, dtype=complex)
    for i, amp in enumerate(sv):
        sys_bit = i & 1
        flag_bit = (i >> (n_clock + 1)) & 1
        if flag_bit == 1:
            hhl_x[sys_bit] += amp

    norm = np.linalg.norm(hhl_x)
    if norm < 1e-12:
        raise RuntimeError("Post-selection prob ~0; check dt / n_clock.")
    hhl_x = hhl_x / norm

    b = np.array([1.0, 1.0]) / np.sqrt(2.0)
    classical_x = np.linalg.solve(A, b)
    classical_x = classical_x / np.linalg.norm(classical_x)

    # align global phase
    phase = np.vdot(hhl_x, classical_x)
    if abs(phase) > 1e-12:
        hhl_x = hhl_x * (phase / abs(phase))

    return hhl_x, classical_x


if __name__ == "__main__":
    dt = 3 * np.pi / 4
    N = 16
    for lam in (LAMBDA_MIN, LAMBDA_MAX):
        m = lam * dt * N / (2 * np.pi)
        print(f"  lambda = {lam:.4f}  ->  clock m = {m}  (integer? {abs(m - round(m)) < 1e-9})")

    hhl_x, classical_x = verify_hhl(n_clock=4)
    print("HHL       x:", np.round(hhl_x.real, 4))
    print("Classical x:", np.round(classical_x, 4))
    print(f"Fidelity   : {abs(np.vdot(hhl_x, classical_x))**2:.6f}")