import numpy as np
import pytest
from ekore_rs import Cache, ome_ut
from numpy.testing import assert_allclose


@pytest.mark.parametrize("order, expected_shape", [(0, (0, 3, 3)), (1, (1, 3, 3))])
def test_a_singlet_shape(order, expected_shape):
    c = Cache(1.0 + 1.0j)
    a = ome_ut.A_singlet(order, c, nf=5, L=0.0)
    assert a.shape == expected_shape
    assert a.dtype == np.complex128


@pytest.mark.parametrize("order, expected_shape", [(0, (0, 2, 2)), (1, (1, 2, 2))])
def test_a_non_singlet_shape(order, expected_shape):
    c = Cache(1.0 + 1.0j)
    a = ome_ut.A_non_singlet(order, c, nf=5, L=0.0)
    assert a.shape == expected_shape
    assert a.dtype == np.complex128


def test_a_non_singlet():
    nf = 5
    L = 1.0
    c = Cache(1.0 + 1.0j)

    a = ome_ut.A_non_singlet(1, c, nf, L)

    assert_allclose(a[0], np.zeros((2, 2)), atol=1e-14)


def test_a_singlet():
    nf = 5
    L = 1.0
    c = Cache(1.0 + 1.0j)

    a = ome_ut.A_singlet(1, c, nf, L)

    expected = np.array(
        [
            [-2.0 / 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [complex(-752.0 / 75.0, 112.0 / 25.0), 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    assert_allclose(a[0], expected, atol=1e-12)


def test_guards_invalid_order_raises():
    nf = 4
    L = 0.0
    c = Cache(1.234 + 0.0j)

    with pytest.raises(ValueError):
        ome_ut.A_singlet(2, c, nf, L)
    with pytest.raises(ValueError):
        ome_ut.A_non_singlet(2, c, nf, L)
