import numpy as np
import pytest
from ekore_rs import Cache
from ekore_rs.ome_ps import A_non_singlet, A_singlet

from ekore.operator_matrix_elements.polarized import space_like as reference

MOMENTS = [
    1e-4 + 2e-4j,
    1.0 + 0j,
    1.0 + 1e-5j,
    1.99999 + 0j,
    2.0 - 1e-5j,
    2.0 + 0j,
    3.0 + 0j,
    5.0 + 0j,
    0.4 + 0.8j,
    0.4 - 0.8j,
    -0.6 + 1.2j,
    -0.6 - 1.2j,
    -3.5 + 2.25j,
    2.0 + 0.75j,
    7.0 - 4.0j,
    20.0 + 0j,
    5.0 + 24.0j,
    28.0 - 9.0j,
]


@pytest.mark.parametrize("n", MOMENTS)
@pytest.mark.parametrize("nf", [3, 4, 5, 6])
@pytest.mark.parametrize("L", [-1.5, 0.0, 2.0])
def test_matching_towers(n, nf, L):
    cache = Cache(n)
    for order in (0, 1, 2):
        singlet = A_singlet(order, cache, nf=nf, L=L)
        non_singlet = A_non_singlet(order, cache, nf=nf, L=L)
        for actual, expected, dim in (
            (singlet, reference.A_singlet((order, 0), n, nf, L), 3),
            (non_singlet, reference.A_non_singlet((order, 0), n, L), 2),
        ):
            assert actual.shape == (order, dim, dim)
            assert actual.dtype == np.complex128
            assert actual.flags.c_contiguous
            np.testing.assert_allclose(
                actual, expected, rtol=1e-13, atol=1e-14, equal_nan=False
            )


@pytest.mark.parametrize("tower", [A_non_singlet, A_singlet])
def test_unsupported_order(tower):
    with pytest.raises(ValueError, match="matching_order_qcd"):
        tower(3, Cache(2 + 0j), 4, 0.0)
