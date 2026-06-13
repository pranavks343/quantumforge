"""Tests for VQE on H₂."""
import numpy as np
import pytest

from quantumforge.core.backend import Backend
from quantumforge.algorithms.vqe import (
    H2_HAMILTONIAN_2Q,
    H2_EXACT_GROUND_STATE_ENERGY,
    hardware_efficient_ansatz,
    run_vqe,
)


def test_vqe_h2_chemical_accuracy():
    """VQE on H₂ reaches chemical accuracy (1 mHa) of FCI ground state."""
    np.random.seed(42)
    ansatz, params = hardware_efficient_ansatz(n_qubits=2, n_layers=2)
    sv = Backend.get("statevector")
    
    final_energy, _, history = run_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        ansatz=ansatz,
        parameter_list=params,
        backend=sv,
        max_iter=300,
    )
    
    error = abs(final_energy - H2_EXACT_GROUND_STATE_ENERGY)
    assert error < 0.001, f"Error {error*1000:.3f} mHa exceeds chemical accuracy"


def test_vqe_convergence_decreasing():
    """VQE energy should be monotonically decreasing on average (with noise allowed)."""
    np.random.seed(0)
    ansatz, params = hardware_efficient_ansatz(n_qubits=2, n_layers=2)
    sv = Backend.get("statevector")
    
    _, _, history = run_vqe( 
        hamiltonian=H2_HAMILTONIAN_2Q,
        ansatz=ansatz,
        parameter_list=params,
        backend=sv,
        max_iter=100,
    )
    # Last 10 iterations should be lower than first 10
    assert np.mean(history[-10:]) < np.mean(history[:10])