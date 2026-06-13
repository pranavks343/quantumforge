"""Grover's algorithm: oracle, diffuser, and full circuit construction."""

import math
from qiskit import QuantumCircuit

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler


def make_marked_oracle(n: int, marked: int) -> QuantumCircuit:
    """Phase oracle that flips the sign of |marked⟩."""
    qc = QuantumCircuit(n, name=f"Oracle({marked})")

    # Flip qubits where `marked` has a 0 bit -> |marked⟩ becomes |11...1⟩
    zero_bits = [i for i in range(n) if not (marked >> i) & 1]
    for q in zero_bits:
        qc.x(q)

    # Multi-controlled Z on |11...1⟩ via H-MCX-H on the last qubit
    if n == 1:
        qc.z(0)
    else:
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)

    # Uncompute the X gates
    for q in zero_bits:
        qc.x(q)

    return qc


def make_diffuser(n: int) -> QuantumCircuit:
    """Grover diffuser: reflection about the uniform superposition."""
    qc = QuantumCircuit(n, name="Diffuser")
#Here, the phase of the marked state is already negative. By making that again negative, we are making that into a higher phase that is a positive phase. This is the reflection about the mean step. The diffuser is a reflection about the mean, and the oracle is a reflection about the marked state. By applying both, we are effectively rotating the state vector towards the marked state in the Hilbert space.
    qc.x(range(n))

    if n == 1:
        qc.z(0)
    else:
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)

    qc.x(range(n))
    qc.h(range(n))

    return qc


def build_grover_circuit(n: int, marked: int, n_iterations: int) -> QuantumCircuit:
    """Full Grover circuit: superposition -> (oracle + diffuser) x k -> measure."""
    qc = QuantumCircuit(n, n)

    qc.h(range(n))

    oracle = make_marked_oracle(n, marked)
    diffuser = make_diffuser(n)

    for _ in range(n_iterations):
        qc.compose(oracle, inplace=True)
        qc.compose(diffuser, inplace=True)

    qc.measure(range(n), range(n))
    return qc


def optimal_iterations(n: int, n_marked: int = 1) -> int:
    """Optimal Grover iteration count: ⌊π/4 · √(N/M)⌋."""
    N = 2 ** n
    return int(math.floor((math.pi / 4) * math.sqrt(N / n_marked)))


def run_grover(n: int, marked: int, backend: Backend, n_marked: int = 1) -> int:
    """Build, run, and return the most-frequent measured bitstring as int."""
    k = optimal_iterations(n, n_marked)
    qc = build_grover_circuit(n, marked, k)

    result = run_sampler(qc, backend, shots=4096)
    top_bitstring = max(result.counts, key=result.counts.get)

    return int(top_bitstring, 2)

