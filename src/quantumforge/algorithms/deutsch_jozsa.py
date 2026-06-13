from qiskit import QuantumCircuit
from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_sampler



def build_dj_circuit(oracle: QuantumCircuit, n: int) -> QuantumCircuit :

    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(n)

    for q in range(n):
        qc.h(q)

    qc.barrier()

    qc.compose(oracle, qubits=range(n + 1), inplace=True)

    qc.barrier()

    for q in range(n):
        qc.h(q)

    qc.measure(range(n), range(n))
    return qc



def make_constant_oracle(n: int, value: int) -> QuantumCircuit:
    assert value in (0, 1), "Value must be 0 or 1"


    """ value = 0 means f(x)=0 for all inputs
       value = 1 means f(x)=1 for all inputs """
    
    
    qc = QuantumCircuit(n + 1, name=f"constant_{value}")
    if value == 1:
        qc.x(n)
    return qc

def make_balanced_oracle(n:int,secret:int)->QuantumCircuit:
    assert 1 <= secret < 2**n, "secret must be nonzero n-bit int (else f is constant 0)"
    qc = QuantumCircuit(n + 1, name=f"bal_{secret:0{n}b}")
    for i in range(n):
        if (secret >> i) & 1:
            qc.cx(i, n)

    return qc


def run_dj(oracle: QuantumCircuit, n: int, backend: Backend) -> str:
    qc = build_dj_circuit(oracle, n)
    result = run_sampler(qc, backend, shots=1024)
    return max(result.counts, key=result.counts.get)

def is_constant(measurement: str) -> bool:
    """All-zeros ⇒ constant. Anything else ⇒ balanced."""
    return set(measurement) == {"0"}


#test :-


# uv run python -c "
# from quantumforge.core.backend import Backend
# from quantumforge.algorithms.deutsch_jozsa import (
#     make_constant_oracle, make_balanced_oracle, run_dj, is_constant,
# )

# sv = Backend.get('statevector')
# n = 3

# # Constant-0 oracle -> all zeros -> constant
# r0 = run_dj(make_constant_oracle(n, 0), n, sv)
# print(f'constant-0: {r0}  is_constant={is_constant(r0)}')
# assert r0 == '000' and is_constant(r0)

# # Constant-1 oracle -> still all zeros -> constant
# r1 = run_dj(make_constant_oracle(n, 1), n, sv)
# print(f'constant-1: {r1}  is_constant={is_constant(r1)}')
# assert r1 == '000' and is_constant(r1)

# # Balanced oracle (secret=0b101) -> non-zero -> balanced (returns the secret)
# rb = run_dj(make_balanced_oracle(n, 0b101), n, sv)
# print(f'balanced:   {rb}  is_constant={is_constant(rb)}')
# assert rb != '000' and not is_constant(rb)

# print('DJ smoke test passed.')
# "



