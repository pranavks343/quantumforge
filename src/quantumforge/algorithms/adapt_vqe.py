from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import QuantumCircuit,Parameter
from quantumforge.core.primitives import run_estimator
from qiskit.providers import Backend
from typing import List
import numpy as np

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

    # Sanity check: this should equal its own negative conjugate transpose.
    assert (double_excitation.adjoint() + double_excitation).simplify().coeffs.size == 0 \
        or len((double_excitation.adjoint() + double_excitation).simplify().coeffs) == 0, \
        "Generator is not anti-Hermitian"

    return [double_excitation]





def operator_gradient(
    operator: SparsePauliOp,
    current_ansatz: QuantumCircuit,
    current_params: np.ndarray,
    parameter_list: list[Parameter],
    hamiltonian: SparsePauliOp,
    backend: Backend,
) -> float:
    """Compute ADAPT-VQE gradient |< [H, A] >|."""

    # Prepare the current variational state |ψ⟩
    bound_circuit = current_ansatz.assign_parameters(
        dict(zip(parameter_list, current_params))
    )

    # Build the commutator [H, A] = HA - AH
    commutator = (hamiltonian @ operator - operator @ hamiltonian).simplify()

    # Zero gradient if the commutator vanishes
    if len(commutator.paulis) == 0:
        return 0.0

    # Measure <ψ|[H,A]|ψ>
    expectation_value = run_estimator(bound_circuit, commutator, backend)

    # ADAPT-VQE ranks operators by gradient magnitude
    return abs(expectation_value)