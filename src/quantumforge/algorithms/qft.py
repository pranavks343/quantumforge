import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


def build_qft_circuit(n: int, do_swaps: bool = True) -> QuantumCircuit:
    """Build n-qubit QFT from H + controlled phase gates."""
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.h(i)
        for j in range(i + 1, n):
            qc.cp(np.pi / (2 ** (j - i)), j, i)
    if do_swaps:
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
    return qc


def build_inverse_qft_circuit(n: int, do_swaps: bool = True) -> QuantumCircuit:
    """Manual inverse QFT: reversed gate order, negated phases."""
    qc = QuantumCircuit(n)
    if do_swaps:
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            qc.cp(-np.pi / (2 ** (j - i)), j, i)
        qc.h(i)
    return qc


def verify_qft(n: int) -> bool:
    """Compare circuit QFT vs numpy.fft.fft on all basis states."""
    qft = build_qft_circuit(n, do_swaps=True)
    N = 2 ** n

    for x in range(N):
        # Prep |x>. Qiskit is little-endian: qubit 0 = LSB.
        qc = QuantumCircuit(n)
        for k in range(n):
            if (x >> k) & 1:
                qc.x(k)
        qc.compose(qft, inplace=True)

        circuit_state = Statevector(qc).data

        # numpy reference: FFT of basis vector e_x, normalized by 1/sqrt(N).
        basis = np.zeros(N, dtype=complex)
        basis[x] = 1.0
        # np.fft.fft uses e^{-2πi kx/N}; QFT convention is e^{+2πi kx/N}.
        # Use ifft * N to match the +sign convention, then divide by sqrt(N).
        expected = np.fft.ifft(basis) * np.sqrt(N)

        if not np.allclose(circuit_state, expected, atol=1e-10):
            return False
    return True


# ---------- self-checks ----------
if __name__ == "__main__":
    # 1. n=1 reduces to Hadamard
    qft1 = build_qft_circuit(1)
    h1 = QuantumCircuit(1); h1.h(0)
    assert Operator(qft1).equiv(Operator(h1)), "n=1 should equal H"
    print("✓ n=1 is Hadamard")

    # 2. n=2, input |01> (x=1, qubit 0 set) -> (1, i, -1, -i)/2
    qc = QuantumCircuit(2); qc.x(0)
    qc.compose(build_qft_circuit(2), inplace=True)
    state = Statevector(qc).data
    expected = np.array([1, 1j, -1, -1j]) / 2
    assert np.allclose(state, expected, atol=1e-10), f"got {state}"
    print("✓ n=2, |01⟩ → (1, i, -1, -i)/2")

    # 3. Manual inverse == .inverse()
    for n in range(1, 5):
        qft = build_qft_circuit(n)
        iqft_manual = build_inverse_qft_circuit(n)
        iqft_builtin = qft.inverse()
        assert Operator(iqft_manual).equiv(Operator(iqft_builtin)), f"inverse mismatch n={n}"
    print("✓ manual inverse == .inverse() for n=1..4")

    # 4. QFT ∘ IQFT == identity
    for n in range(1, 5):
        qft = build_qft_circuit(n)
        iqft = build_inverse_qft_circuit(n)
        identity = Operator(np.eye(2 ** n))  # empty circuit = identity
        combined = Operator(qft).compose(Operator(iqft))
        assert combined.equiv(Operator(identity)), f"QFT·IQFT ≠ I for n={n}"
    print("✓ QFT ∘ IQFT = I for n=1..4")

    # 5. numpy FFT comparison
    for n in range(1, 5):
        assert verify_qft(n), f"verify_qft failed for n={n}"
    print("✓ verify_qft passes for n=1..4")

    print("\nAll checks passed.")