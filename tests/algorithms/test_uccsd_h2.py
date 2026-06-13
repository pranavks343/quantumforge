"""Tests for the minimal H₂ UCCSD ansatz."""

from __future__ import annotations

import numpy as np

from quantumforge.algorithms.uccsd_h2 import uccsd_h2_ansatz
from quantumforge.algorithms.vqe import (
    H2_EXACT_GROUND_STATE_ENERGY,
    H2_HAMILTONIAN_2Q,
    run_vqe,
)
from quantumforge.core.backend import Backend


def test_uccsd_h2_ansatz_structure() -> None:
    """The ansatz should be a 2-qubit, 1-parameter circuit with the HF prep."""
    ansatz, params = uccsd_h2_ansatz()

    assert ansatz.num_qubits == 2
    assert len(params) == 1
    assert ansatz.count_ops() == {"x": 1, "cx": 2, "ry": 1}


def test_uccsd_h2_vqe_reaches_ground_state() -> None:
    """VQE with the UCCSD H₂ ansatz should match the exact ground energy."""
    np.random.seed(42)
    ansatz, params = uccsd_h2_ansatz()
    backend = Backend.get("statevector")

    final_energy, _, history = run_vqe(
        hamiltonian=H2_HAMILTONIAN_2Q,
        ansatz=ansatz,
        parameter_list=params,
        backend=backend,
        max_iter=100,
    )

    assert abs(final_energy - H2_EXACT_GROUND_STATE_ENERGY) < 1e-3
    assert len(history) > 0