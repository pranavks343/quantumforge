"""Bernstein-Vazirani: recover a hidden bitstring s from f(x) = s·x mod 2 in one query."""
from qiskit import QuantumCircuit, result

from quantumforge.core.backend import Backend
from quantumforge.algorithms.deutsch_jozsa import (
    make_balanced_oracle,
    build_dj_circuit,
)
from quantumforge.core.primitives import run_sampler


def make_bv_oracle(n: int, secret: int) -> QuantumCircuit:
    """The BV oracle is the same as DJ's balanced oracle: f(x) = secret · x mod 2."""
    return make_balanced_oracle(n,secret)


def run_bv(secret: int, n: int, backend: Backend) -> int:
    """Run BV and return the recovered secret as an integer."""
    oracle=make_bv_oracle(n,secret)
    circuit = build_dj_circuit(oracle, n)
    result = run_sampler(circuit, backend, shots=1024)
    measured = max(result.counts, key=result.counts.get)
    return int(measured,2)
