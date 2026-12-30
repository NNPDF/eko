"""Convergence of the iterated singlet solution at fixed nf."""

import numpy as np
import pytest
from numpy.polynomial.polynomial import polyval
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from eko import beta, mellin
from eko.kernels import singlet
from ekore.anomalous_dimensions.unpolarized import space_like


def _midpoint(generator, grid):
    """Exponentiate each midpoint, with later steps acting from the left."""
    op = np.eye(2, dtype=complex)
    for lo, hi in zip(grid[:-1], grid[1:]):
        op = expm((hi - lo) * generator((hi + lo) / 2)) @ op
    return op


@pytest.mark.isolated
@pytest.mark.parametrize("order", [(2, 0), (3, 0)])
@pytest.mark.parametrize("a0, a1", [(0.012, 0.011), (0.024, 0.012), (0.012, 0.024)])
def benchmark_singlet_iterations(order, a0, a1):
    """Compare relative Frobenius errors against a direct solve of dE/da."""
    nf = 4
    n = mellin.Path(0.55, np.log(1e-3), True).n
    gamma = space_like.gamma_singlet(order, n, nf, (0,) * 7)
    betas = np.array([beta.beta_qcd((i + 2, 0), nf) for i in range(order[0])])

    def generator(a):
        return polyval(a, gamma) / (a * polyval(a, betas))

    def log_generator(t):
        # Changing variables to t = log(a) also changes the integration measure.
        a = np.exp(t)
        return a * generator(a)

    def rhs(a, op):
        return (generator(a) @ op.reshape(2, 2)).ravel()

    sol = solve_ivp(
        rhs,
        (a0, a1),
        np.eye(2, dtype=complex).ravel(),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    assert sol.success, sol.message
    ref = sol.y[:, -1].reshape(2, 2)

    print(f"\norder = {order}, a_s = {a0} -> {a1}")
    print("steps  iterate-exact   uniform in a   log midpoint")
    errors = []
    for steps in (5, 10, 20, 40):
        current = singlet.eko_iterate(gamma, a1, a0, betas, order, steps)
        grid = np.geomspace(a0, a1, steps + 1)
        np.testing.assert_allclose(
            current, _midpoint(generator, grid), rtol=1e-11, atol=1e-13
        )

        uniform = _midpoint(generator, np.linspace(a0, a1, steps + 1))
        log_mid = _midpoint(log_generator, np.log(grid))
        ops = np.array([current, uniform, log_mid])
        errors.append(np.linalg.norm(ops - ref, axis=(1, 2)) / np.linalg.norm(ref))
        print(f"{steps:5d}", *(f"{err:14.3e}" for err in errors[-1]))

    # Halving the step size should reduce the global midpoint error fourfold.
    errors = np.array(errors)
    np.testing.assert_allclose(errors[:-1] / errors[1:], 4, rtol=0.05)
