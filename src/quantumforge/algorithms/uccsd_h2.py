"""Single-parameter UCCSD ansatz for H₂ in the 2-qubit tapered representation."""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


def uccsd_h2_ansatz() -> tuple[QuantumCircuit, list[Parameter]]:
    """Build the minimal H₂ UCCSD ansatz on 2 qubits.

    The circuit prepares the Hartree-Fock reference state |01⟩ and applies the
    single double-excitation block used in the tapered 2-qubit H₂ mapping.
    """
    theta = Parameter("θ")
    qc = QuantumCircuit(2)

    # Hartree-Fock reference state for the tapered H₂ problem.
    qc.x(0)

    # Minimal UCCSD excitation mixer:
# Start from Hartree-Fock |01⟩.
# First CNOT maps |01⟩ → |11⟩ so the rotation can act on the excitation path.
# RY(θ) creates a superposition, not a direct flip:
#     |11⟩ → cos(θ/2)|11⟩ - sin(θ/2)|10⟩
# Second CNOT maps the state back to the molecular basis:
#     |11⟩ → |01⟩ and |10⟩ stays |10⟩
# Final state ≈ cos(θ/2)|01⟩ - sin(θ/2)|10⟩.
# So θ controls how much excited configuration is mixed with Hartree-Fock.
    qc.cx(0, 1)
    qc.ry(theta, 0)
    qc.cx(0, 1)

    return qc, [theta]


def main() -> None:
    """Small demo that reuses the existing VQE machinery."""
    import numpy as np

    from quantumforge.algorithms.vqe import (
        H2_EXACT_GROUND_STATE_ENERGY,
        H2_HAMILTONIAN_2Q,
        run_vqe,
    )
    from quantumforge.core.backend import Backend

    np.random.seed(42)
    ansatz, params = uccsd_h2_ansatz()
    backend = Backend.get("statevector")

    final_energy, optimal_params, energy_history = run_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        ansatz=ansatz,
        parameter_list=params,
        backend=backend,
        max_iter=100,
    )

    print("H₂ UCCSD VQE")
    print(f"Parameters: {len(params)}")
    print(f"Exact energy: {H2_EXACT_GROUND_STATE_ENERGY:.6f} Ha")
    print(f"Final energy: {final_energy:.6f} Ha")
    print(f"Optimal θ: {optimal_params[0]:.6f}")
    print(f"Iterations: {len(energy_history)}")


if __name__ == "__main__":
    main()