"""Check how the resummed corrections enter, with a stub in place of HELLN.

The library itself is compared to its fast evaluation by
``extras/hell/check_shim.sh``.
"""

import numpy as np
import pytest
from scipy.linalg import expm

import ekore.anomalous_dimensions.unpolarized.space_like as ad
import ekore.operator_matrix_elements.unpolarized.space_like as ome
from eko import beta, hell, mellin
from eko.evolution_operator.quad_ker import (
    MatchingMethods,
    QuadKerBase,
    build_ome,
    ome_matrix,
)
from eko.kernels import EvoMethods
from eko.kernels import singlet as s

NF = 4
N = 1.7 + 0.8j
# all different: gg, gq, qg, qq, hg, hq
COEFFS = np.array([1.0, 0.45, 0.3 + 0.1j, 0.12, 0.2 - 0.3j, 0.07])


@pytest.fixture
def fake_dp(monkeypatch):
    """Replace HELLN with a simple function, recording the matching order."""
    orders = []

    def dp(fo, as_phys, n_re, n_im):
        orders.append(fo)
        # HELL has the pole at 0 instead of 1
        return COEFFS * as_phys**2 / complex(n_re, n_im)

    monkeypatch.setattr(hell, "dp", dp)
    return orders


@pytest.mark.parametrize("order", [2, 3, 4])
def test_iterate(order, fake_dp):
    """Solve df/dlnmu2 = (P + Delta P) f step by step."""
    a0, a1, steps = 0.03, 0.02, 4
    gamma = ad.gamma_singlet((order, 0), N, NF, (0,) * 7, True)
    ref = np.eye(2)
    a_steps = np.geomspace(a0, a1, steps + 1)
    for low, high in zip(a_steps[:-1], a_steps[1:]):
        a = (low + high) / 2
        gg, gq, qg, qq = (COEFFS * (4 * np.pi * a) ** 2 / (N - 1))[:4]
        # P = - gamma, in the basis (Sigma, g)
        p = -sum(gamma[i] * a ** (i + 1) for i in range(order))
        p = p + np.array([[qq, qg], [gq, gg]])
        dadlnmu2 = -sum(
            beta.beta_qcd((2 + i, 0), NF) * a ** (i + 2) for i in range(order)
        )
        ref = expm(p / dadlnmu2 * (high - low)) @ ref

    def solve(use_hell):
        return s.dispatcher(
            (order, 0),
            EvoMethods.ITERATE_EXACT,
            gamma,
            a1,
            a0,
            NF,
            steps,
            (10, 0),
            N,
            use_hell,
        )

    np.testing.assert_allclose(solve(True), ref, rtol=1e-10)
    assert set(fake_dp) == {order - 1}
    # and it matters
    assert np.abs(solve(False) / ref - 1).min() > 1e-4


@pytest.mark.parametrize("order", [1, 2, 3])
def test_matching(order, fake_dp):
    a_s = 0.03
    u, logx = 0.6, np.log(1e-3)
    n = mellin.Path(u, logx, True).n

    def matrix(method, use_hell, L=0.0):
        return ome_matrix(
            QuadKerBase(u, True, logx, 100),
            (order, 0),
            a_s,
            NF,
            L,
            1,
            0.0,
            method,
            False,
            False,
            False,
            use_hell,
        )

    forward = build_ome(
        ome.A_singlet((order, 0), n, NF, 0.0, False),
        (order, 0),
        a_s,
        MatchingMethods.FORWARD,
    )
    # basis: g, Sigma, h+
    forward[2, :2] += (COEFFS * (4 * np.pi * a_s) ** 2 / (n - 1))[4:]
    res = matrix(MatchingMethods.FORWARD, True)
    np.testing.assert_allclose(res, forward, rtol=1e-12)
    res = matrix(MatchingMethods.BACKWARD_EXACT, True)
    np.testing.assert_allclose(res @ forward, np.eye(3), atol=1e-10)
    assert set(fake_dp) == {order}
    # unsupported
    with pytest.raises(NotImplementedError, match="expanded"):
        matrix(MatchingMethods.BACKWARD_EXPANDED, True)
    with pytest.raises(NotImplementedError, match="muF = mh"):
        matrix(MatchingMethods.FORWARD, True, 0.5)


def test_configure(monkeypatch, tmp_path):
    monkeypatch.setattr(hell, "_DSO", object())
    monkeypatch.setattr(hell, "_ACTIVE", False)
    with pytest.raises(RuntimeError, match="is required"):
        hell.configure()
    with pytest.raises(RuntimeError, match="does not exist"):
        hell.configure(data=tmp_path / "missing")
    assert not hell.is_active()
