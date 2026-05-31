#Variational Quantum Eigensolver (VQE) implementation for the H₂ molecule using a hardware-efficient ansatz and COBYLA optimization.
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from quantumforge.core.backend import Backend
from quantumforge.core.primitives import run_estimator


H2_HAMILTONIAN_2Q = SparsePauliOp.from_list([
    ("II", -1.0523732),
    ("IZ",  0.39793742),
    ("ZI", -0.3979374),
    ("ZZ", -0.0112801),
    ("XX",  0.18093119),
])

H2_EXACT_GROUND_STATE_ENERGY = -1.857275


def hardware_efficient_ansatz(
    n_qubits: int,
    n_layers: int,
) -> tuple[QuantumCircuit, list[Parameter]]:
    qc = QuantumCircuit(n_qubits)
    params: list[Parameter] = []

    for layer in range(n_layers):
        for q in range(n_qubits):
            theta = Parameter(f"θ_{layer}_{q}")
            phi = Parameter(f"φ_{layer}_{q}")
            qc.ry(theta, q)
            qc.rz(phi, q)
            params.extend([theta, phi])
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)

    for q in range(n_qubits):
        theta = Parameter(f"θ_final_{q}")
        phi = Parameter(f"φ_final_{q}")
        qc.ry(theta, q)
        qc.rz(phi, q)
        params.extend([theta, phi])

    return qc, params


def evaluate_energy(
    params: list[float],
    ansatz: QuantumCircuit,
    parameter_list: list[Parameter],
    hamiltonian: SparsePauliOp,
    backend: Backend,
    precision: float = 0.01,
) -> float:
    bound_circuit = ansatz.assign_parameters(dict(zip(parameter_list, params)))
    result = run_estimator(
        bound_circuit,
        [hamiltonian],
        backend,
        precision=precision,
    )
    return float(result.expectation_values[0])


def run_vqe(
    hamiltonian: SparsePauliOp,
    ansatz: QuantumCircuit,
    parameter_list: list[Parameter],
    backend: Backend,
    initial_params: np.ndarray | None = None,
    max_iter: int = 200,
) -> tuple[float, np.ndarray, list[float]]:
    from scipy.optimize import minimize

    n_params = len(parameter_list)
    if initial_params is None:
        initial_params = np.random.normal(scale=0.01, size=n_params)

    energy_history: list[float] = []

    def objective(theta: np.ndarray) -> float:
        energy = evaluate_energy(
            params=list(theta),
            ansatz=ansatz,
            parameter_list=parameter_list,
            hamiltonian=hamiltonian,
            backend=backend,
        )
        energy_history.append(energy)
        return energy

    result = minimize(
        objective,
        initial_params,
        method="COBYLA",
        options={"maxiter": max_iter, "disp": False},
    )

    return float(result.fun), np.asarray(result.x), energy_history


def main() -> None:
    np.random.seed(42)
    n_qubits = 2
    n_layers = 2
    ansatz, parameter_list = hardware_efficient_ansatz(n_qubits, n_layers)
    backend = Backend.get("statevector")   

    print(f"H₂ VQE — {n_qubits} qubits, {n_layers} layers")
    print(f"Parameters: {len(parameter_list)}")
    print(f"Exact ground state energy: {H2_EXACT_GROUND_STATE_ENERGY:.6f} Ha")
    print("-" * 50)

    final_energy, optimal_params, energy_history = run_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        ansatz=ansatz,
        parameter_list=parameter_list,
        backend=backend,
        max_iter=200,
    )

    error = abs(final_energy - H2_EXACT_GROUND_STATE_ENERGY)
    chemical_accuracy = 1.6e-3

    print(f"VQE final energy:  {final_energy:.6f} Ha")
    print(f"Exact energy:      {H2_EXACT_GROUND_STATE_ENERGY:.6f} Ha")
    print(f"Absolute error:    {error:.6f} Ha")
    print(f"Chemical accuracy: {'✓ achieved' if error < chemical_accuracy else '✗ not achieved'}")
    print(f"Iterations:        {len(energy_history)}")


if __name__ == "__main__":
    main()