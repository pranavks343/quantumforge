"""
src/quantumforge/algorithms/qpe.py

Quantum Phase Estimation (QPE).

Estimates eigenphase φ of unitary U with U|ψ⟩ = e^(2πiφ)|ψ⟩.
Layout: prep |ψ⟩ → H on ancillas → controlled-U^(2^k) → inverse QFT → measure.
"""

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler
from quantumforge.algorithms.qft import build_inverse_qft_circuit


def build_qpe_circuit(
    unitary: QuantumCircuit,
    n_ancilla: int,
    eigenvector_prep: QuantumCircuit | None = None,
) -> QuantumCircuit:
    """
    Build the QPE circuit.

    Ancilla register: n_ancilla precision qubits (only these are measured).
    System register: unitary.num_qubits qubits, holds |ψ⟩.
    """
    n_sys = unitary.num_qubits

    anc = QuantumRegister(n_ancilla, name="anc")
    sys = QuantumRegister(n_sys, name="sys")
    creg = ClassicalRegister(n_ancilla, name="c")
    qc = QuantumCircuit(anc, sys, creg)

    # 1. Prepare eigenstate |ψ⟩ (else leave |0...0⟩)
    if eigenvector_prep is not None:
        qc.compose(eigenvector_prep, qubits=sys, inplace=True)

    # 2. Hadamard on ancillas
    qc.h(anc)

    # 3. Controlled-U^(2^k): build controlled-U once, apply 2^k times for ancilla k
    controlled_u = unitary.control(1)
    for k in range(n_ancilla):
        for _ in range(2 ** k):
            qc.compose(controlled_u, qubits=[anc[k], *sys], inplace=True)

    # 4. Inverse QFT on ancillas (our own implementation)
    iqft = build_inverse_qft_circuit(n_ancilla, do_swaps=False).to_gate(label="iQFT")
    qc.append(iqft, anc)

    # 5. Measure ancillas: ancilla[k] -> creg[k]
    qc.measure(anc, creg)

    return qc


def make_t_gate_unitary() -> QuantumCircuit:
    """
    T gate: eigenvalue e^(iπ/4) = e^(2πi · 1/8) on |1⟩.
    Eigenphase φ = 1/8 = 0.001₂ exactly. Canonical QPE test.
    """
    qc = QuantumCircuit(1, name="T")
    qc.t(0)
    return qc


def run_qpe(
    unitary: QuantumCircuit,
    eigenvector_prep: QuantumCircuit,
    n_ancilla: int,
    backend: Backend,
) -> float:
    """
    Run QPE via run_sampler, return estimated phase φ ∈ [0, 1).

    Endianness note: this parses the bitstring as Qiskit prints it
    (rightmost char = creg[0] = ancilla[0]). Verify with raw counts
    on the T-gate test before trusting; flip if needed.
    """
    qc = build_qpe_circuit(unitary, n_ancilla, eigenvector_prep)
    result = run_sampler(qc, backend, shots=4096)
    counts = result.counts

    # DEBUG: keep this in until endianness is verified on T-gate test
    # print(f"[run_qpe] counts = {counts}")

    best = max(counts, key=counts.get)
    phase = int(best[::-1], 2) / (2 ** n_ancilla)
    return phase






def main() -> None:
    """
    Demo run for QPE using the T gate.

    T|1⟩ = e^(iπ/4)|1⟩
          = e^(2πi * 1/8)|1⟩

    So the expected phase is φ = 1/8 = 0.125.
    With 3 ancilla qubits, QPE should estimate it exactly as 0.001₂.
    """

    # 1. Number of precision qubits
    n_ancilla = 3

    # 2. Unitarty whose phase we want to estimate
    unitary = make_t_gate_unitary()

    # 3. Prepare eigenvector |1⟩ because T gate has phase 1/8 on |1⟩
    eigenvector_prep = QuantumCircuit(1, name="prepare_|1>")
    eigenvector_prep.x(0)

    # 4. Choose backend
    # Change this line if your Backend class uses a different constructor.
    backend = Backend()

    # 5. Build circuit
    qc = build_qpe_circuit(
        unitary=unitary,
        n_ancilla=n_ancilla,
        eigenvector_prep=eigenvector_prep,
    )

    print("\nQPE Circuit:")
    print(qc.draw(output="text"))

    # 6. Run QPE
    estimated_phase = run_qpe(
        unitary=unitary,
        eigenvector_prep=eigenvector_prep,
        n_ancilla=n_ancilla,
        backend=backend,
    )

    expected_phase = 1 / 8

    print("\nQPE Result")
    print("-" * 40)
    print(f"Expected phase  : {expected_phase}")
    print(f"Estimated phase : {estimated_phase}")
    print(f"Error           : {abs(expected_phase - estimated_phase)}")


if __name__ == "__main__":
    main()