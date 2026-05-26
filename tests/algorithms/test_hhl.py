"""Tests for HHL algorithm on 2x2 toy problem."""
import numpy as np
import pytest

from quantumforge.algorithms.hhl import verify_hhl


def test_hhl_2x2_fidelity():
    """HHL solution matches classical solve with fidelity > 0.999 on toy 2x2."""
    hhl_x, classical_x = verify_hhl(n_clock=4)
    fidelity = abs(np.vdot(hhl_x, classical_x)) ** 2
    assert fidelity > 0.999, f"Fidelity {fidelity:.6f} below threshold"


def test_hhl_solution_real_and_normalized():
    """Solution should be real (modulo global phase) and unit-normalized."""
    hhl_x, _ = verify_hhl(n_clock=4)
    assert np.isclose(np.linalg.norm(hhl_x), 1.0, atol=1e-6)
    # After phase alignment, imaginary parts should be tiny
    assert np.all(np.abs(hhl_x.imag) < 1e-6), f"Non-real components: {hhl_x.imag}"


def test_hhl_eigenvalues_land_on_integer_bins():
    """Sanity check: chosen dt should place both eigenvalues on exact integer clock bins."""
    n_clock = 4
    dt = 3 * np.pi / 4
    N = 2 ** n_clock
    for lam in [2/3, 4/3]:
        m = lam * dt * N / (2 * np.pi)
        assert abs(m - round(m)) < 1e-9, f"Eigenvalue {lam} lands at non-integer m={m}"