from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.circuit.library import PauliEvolutionGate

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_estimator


def h2_operator_pool() -> list[SparsePauliOp]:
    """Anti-Hermitian excitation generators for H2 (2-qubit tapered).

    Each operator A_k satisfies A_k^dagger = -A_k, so exp(theta * A_k)
    is unitary for real theta. This pool is what ADAPT-VQE screens
    over at each iteration (computing <psi| [H, A_k] |psi> for each k
    and picking the operator with largest gradient).

    For the 2-qubit tapered H2 problem, there is exactly one double
    excitation connecting the HF reference |01> to the doubly-excited
    determinant |10>. Its generator is the antisymmetric combination
    of XY and YX, scaled by i to make it anti-Hermitian.
    """
    double_excitation = SparsePauliOp.from_list([
        ("XY", 0.5j),
        ("YX", -0.5j),
    ])

    # Sanity check: A must equal -A^dagger (i.e. A + A^dagger == 0).
    assert np.allclose(
        (double_excitation.adjoint() + double_excitation).simplify().coeffs,
        0,
    ), "Generator is not anti-Hermitian"

    return [double_excitation]


def _commutator(H: SparsePauliOp, A: SparsePauliOp) -> SparsePauliOp:
    """[H, A] = HA - AH, simplified and Pauli-grouped."""
    return (H @ A - A @ H).simplify()


def _expectation(
    circuit: QuantumCircuit,
    observable: SparsePauliOp,
    backend: Backend,
) -> float:
    """<circuit|observable|circuit> via the shared primitives layer.

    `circuit` must already have all parameters bound -- this function
    does no binding itself.
    """
    result = run_estimator(circuit, [observable], backend)
    return result.expectation_values[0]


def run_adapt_vqe(
    hamiltonian: SparsePauliOp,
    operator_pool: list[SparsePauliOp],
    backend: Backend,
    gradient_threshold: float = 1e-3,
    max_operators: int = 10,
) -> tuple[float, QuantumCircuit, list[float]]:
    """ADAPT-VQE main loop.

    At each iteration: screen every operator in the pool by measuring
    <psi| [H, A_k] |psi>, append the highest-gradient operator's
    evolution gate to the ansatz, re-optimize all parameters, repeat
    until the max gradient drops below `gradient_threshold` or
    `max_operators` is reached.

    Returns (final_energy, final_ansatz, gradient_history).
    """
    n_qubits = hamiltonian.num_qubits

    ansatz = QuantumCircuit(n_qubits)
    ansatz.x(0)

    params: list[Parameter] = []
    values: list[float] = []
    gradient_history: list[float] = []
    energy = _expectation(ansatz, hamiltonian, backend)

    for it in range(max_operators):
        bound = ansatz.assign_parameters(dict(zip(params, values))) if params else ansatz

        gradients = [
            abs(_expectation(bound, _commutator(hamiltonian, A), backend))
            for A in operator_pool
        ]

        max_grad = max(gradients)
        gradient_history.append(max_grad)

        if max_grad < gradient_threshold:
            break

        idx = int(np.argmax(gradients))
        a_max = operator_pool[idx]

        # A is anti-Hermitian; G = i*A is Hermitian, and
        # PauliEvolutionGate(G, time=theta) implements exp(-i*theta*G)
        # = exp(-i*theta*i*A) = exp(theta*A), the unitary we actually want.
        theta = Parameter(f"theta_{it}")
        generator = (1j * a_max).simplify()
        ansatz.append(PauliEvolutionGate(generator, time=theta), range(n_qubits))

        params.append(theta)
        values.append(0.0)

        # cost() is defined fresh each iteration and called synchronously
        # within the same iteration via minimize() below. It reads `ansatz`
        # and `params` from the enclosing scope at call time -- which, at
        # that point, already includes this iteration's newly appended
        # gate and parameter (ansatz is mutated in place via .append(),
        # params is mutated in place via .append(), neither is reassigned).
        # Verified empirically: ansatz.depth() and len(params) both grow
        # correctly iteration over iteration, and the optimizer's x vector
        # always matches len(params) -- no stale-closure behavior.
        def cost(x: np.ndarray) -> float:
            bound = ansatz.assign_parameters(dict(zip(params, x)))
            return _expectation(bound, hamiltonian, backend)

        result = minimize(cost, x0=np.array(values), method="COBYLA")
        values = list(result.x)
        energy = float(result.fun)

    final_ansatz = ansatz.assign_parameters(dict(zip(params, values))) if params else ansatz
    return energy, final_ansatz, gradient_history