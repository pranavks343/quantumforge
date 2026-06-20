"""ADAPT-VQE should reach chemical accuracy and discover the minimal ansatz for H₂."""
import numpy as np

from quantumforge.core.backend import Backend
from quantumforge.algorithms.vqe import (
    H2_HAMILTONIAN_2Q,
    H2_EXACT_GROUND_STATE_ENERGY,
)
from quantumforge.algorithms.adapt_vqe import run_adapt_vqe, h2_operator_pool


def test_adapt_vqe_chemical_accuracy():
    """ADAPT-VQE reaches chemical accuracy on H₂."""
    np.random.seed(11)
    sv = Backend.get("statevector")
    pool = h2_operator_pool()

    final_energy, ansatz, grad_history = run_adapt_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        operator_pool=pool,
        backend=sv,
        gradient_threshold=1e-3,
        max_operators=5,
    )
    error = abs(final_energy - H2_EXACT_GROUND_STATE_ENERGY)
    assert error < 0.001, f"Error {error*1000:.3f} mHa exceeds chemical accuracy"


def test_adapt_vqe_minimal_ansatz():
    """For H₂, ADAPT should converge with very few operators (ideally 1)."""
    np.random.seed(11)
    sv = Backend.get("statevector")
    pool = h2_operator_pool()

    _, _, grad_history = run_adapt_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        operator_pool=pool,
        backend=sv,
        gradient_threshold=1e-3,
        max_operators=5,
    )
    # H₂ needs only the double excitation — should converge in 1-2 operators
    assert len(grad_history) <= 2, f"Expected minimal ansatz, used {len(grad_history)} operators"