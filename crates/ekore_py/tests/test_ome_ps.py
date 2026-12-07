import numpy as np
import pytest
from ekore_rs import Cache, ome_ps
from numpy.testing import assert_allclose


@pytest.mark.parametrize(
    "tower, dim", [(ome_ps.A_singlet, 3), (ome_ps.A_non_singlet, 2)]
)
def test_tower_layout(tower, dim):
    cache = Cache(2 + 0.75j)
    full = tower(2, cache, nf=4, L=1.5)
    for order in (0, 1, 2):
        a = tower(order, cache, nf=4, L=1.5)
        assert a.shape == (order, dim, dim)
        assert a.dtype == np.complex128
        assert a.flags.c_contiguous
        np.testing.assert_array_equal(a, full[:order])
    with pytest.raises(ValueError, match="matching_order_qcd"):
        tower(3, cache, nf=4, L=1.5)


@pytest.mark.parametrize("nf", [3, 4, 5, 6])
@pytest.mark.parametrize("L", [-1.5, 0.0, 2.0])
def test_first_moments(nf, L):
    # Bierenbaum et al., Eqs. (141), (144)-(158), (186), with L = ln(mu_F^2/m_h^2).
    cache = Cache(1 + 0j)
    s = ome_ps.A_singlet(2, cache, nf, L)
    ns = ome_ps.A_non_singlet(2, cache, nf, L)
    # These zeros follow from axial-current conservation and heavy-gluon matching.
    # The two-loop expressions cancel several nonzero double-precision terms.
    assert_allclose(ns, 0, atol=1e-13)
    assert_allclose(s[:, 2, 0], 0, atol=1e-13)
    assert_allclose(s[0, 0, 0], -2 * L / 3, rtol=1e-13, atol=1e-14)
    # 3 C_F T_F from the Larin constant, plus the M-scheme shift and scale log.
    assert_allclose(s[1, 2, 1], 2 * (1 + nf) - 8 * L, rtol=1e-13, atol=1e-14)
