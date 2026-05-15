"""Simon's algorithm: recover a hidden period s where f(x) = f(x ⊕ s)."""
from qiskit import QuantumCircuit
from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler


def make_simon_oracle(n: int, s: int) -> QuantumCircuit:
    """Build U_f on 2n qubits where f(x) = f(x ⊕ s)."""
    qc = QuantumCircuit(2 * n)

    # Step 1: copy input → output (makes f initially 1-to-1)
    for i in range(n):
        qc.cx(i, n + i)

    # Step 2: collapse f to 2-to-1 with period s
    if s != 0:
        j = (s & -s).bit_length() - 1          # smallest set bit of s
        for i in range(n):
            if (s >> i) & 1:
                qc.cx(j, n + i)

    return qc


def build_simon_circuit(oracle: QuantumCircuit, n: int) -> QuantumCircuit:
    """H – oracle – H – measure input register."""
    qc = QuantumCircuit(2 * n, n)
    qc.h(range(n))
    qc.compose(oracle, inplace=True)
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def _extract_counts(result) -> dict:
    """Pull a {bitstring: count} dict out of whatever run_sampler returned."""
    # plain dict
    if isinstance(result, dict):
        return result
    # common attribute names
    for attr in ("counts", "quasi_dists", "data"):
        if hasattr(result, attr):
            obj = getattr(result, attr)
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return obj[0]
    # Qiskit PrimitiveResult style: result[0].data.meas.get_counts()
    try:
        return result[0].data.meas.get_counts()
    except Exception:
        pass
    raise TypeError(f"Cannot extract counts from {type(result).__name__}: {dir(result)}")


def run_simon_quantum(s: int, n: int, backend: Backend, shots: int) -> list[int]:
    oracle = make_simon_oracle(n, s)
    circuit = build_simon_circuit(oracle, n)
    result = run_sampler(circuit, backend, shots=shots)

    measurements = []
    for bitstring, count in result.counts.items():
        y = int(bitstring, 2)
        measurements.extend([y] * count)
    return measurements


def find_period(measurements: list[int], n: int) -> int:
    """Classical post-processing: GF(2) Gaussian elimination → null space → s."""
    # filter trivial y=0 measurements
    rows = [[(y >> i) & 1 for i in range(n)] for y in measurements if y != 0]

    # row-reduce over GF(2)
    pivot_row = 0
    pivot_cols = []
    for col in range(n):
        r = next((r for r in range(pivot_row, len(rows)) if rows[r][col]), None)
        if r is None:
            continue
        rows[pivot_row], rows[r] = rows[r], rows[pivot_row]
        for r2 in range(len(rows)):
            if r2 != pivot_row and rows[r2][col]:
                rows[r2] = [a ^ b for a, b in zip(rows[r2], rows[pivot_row])]
        pivot_cols.append(col)
        pivot_row += 1
        if pivot_row == n:
            break

    # solve null space
    free_cols = [c for c in range(n) if c not in pivot_cols]
    if not free_cols:
        return 0

    s_bits = [0] * n
    s_bits[free_cols[0]] = 1
    for i, pc in enumerate(pivot_cols):
        s_bits[pc] = sum(rows[i][fc] * s_bits[fc] for fc in free_cols) % 2
    return sum(b << i for i, b in enumerate(s_bits))


def run_simon(s: int, n: int, backend: Backend) -> int:
    """Orchestrator: collect ~4n measurements, recover s via Gaussian elimination."""
    measurements = run_simon_quantum(s, n, backend, shots=4 * n)
    return find_period(measurements, n)