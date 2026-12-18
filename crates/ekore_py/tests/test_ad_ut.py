import numpy as np
import pytest
from ekore_rs import Cache, ad_ut
from ekore_rs.constants import PID_NSM, PID_NSM_U, PID_NSP, PID_NSV
from numpy.testing import assert_allclose


@pytest.mark.parametrize("order_qcd, expected_len", [(0, 0), (1, 1), (2, 2), (3, 3)])
def test_gamma_ns_qcd_shape(order_qcd, expected_len):
    c = Cache(2.0 + 0.0j)
    g = ad_ut.gamma_ns_qcd(order_qcd, PID_NSP, c, nf=5)
    assert g.shape == (expected_len,)
    assert g.dtype == np.complex128


@pytest.mark.parametrize(
    "order_qcd, expected_shape",
    [(0, (0, 2, 2)), (1, (1, 2, 2)), (2, (2, 2, 2)), (3, (3, 2, 2))],
)
def test_gamma_singlet_qcd_shape(order_qcd, expected_shape):
    c = Cache(2.0 + 0.0j)
    g = ad_ut.gamma_singlet_qcd(order_qcd, c, nf=5)
    assert g.shape == expected_shape
    assert g.dtype == np.complex128


def test_order_qcd_out_of_range_raises():
    c = Cache(2.0 + 0.0j)
    with pytest.raises(ValueError):
        ad_ut.gamma_ns_qcd(4, PID_NSP, c, nf=5)
    with pytest.raises(ValueError):
        ad_ut.gamma_singlet_qcd(4, c, nf=5)


def test_gamma_ns_qcd():
    nf = 5
    c1 = Cache(1.0 + 0.0j)

    r_nsp = ad_ut.gamma_ns_qcd(3, PID_NSP, c1, nf)
    assert_allclose(r_nsp, [0.0, 1.278774602, 60.770703587], atol=1e-7)

    r_nsm = ad_ut.gamma_ns_qcd(3, PID_NSM, c1, nf)
    assert_allclose(r_nsm, [0.0, 1.585785642e-06, 0.000593360], atol=1e-7)

    c2 = Cache(2.0 + 0.0j)
    r_nsm2 = ad_ut.gamma_ns_qcd(3, PID_NSM, c2, nf)
    r_nsv2 = ad_ut.gamma_ns_qcd(3, PID_NSV, c2, nf)
    assert_allclose(r_nsv2[:2], r_nsm2[:2], atol=1e-12)
    assert_allclose(r_nsv2[2], 114.338228278, atol=1e-7)


def test_gamma_singlet_qcd():
    nf = 5
    c = Cache(2.0 + 0.0j)

    g = ad_ut.gamma_singlet_qcd(3, c, nf)

    # LO
    assert_allclose(g[0, 1, 0], -1.0 / 3.0, atol=1e-12)
    assert_allclose(g[0, 1, 1], 10.0 / 3.0, atol=1e-12)

    # NLO
    assert_allclose(g[1, 0, 1], -307.172330861, atol=1e-7)
    assert_allclose(g[1, 1, 0], 4.394040436, atol=1e-7)
    assert_allclose(g[1, 1, 1], -43.940429621, atol=1e-7)

    # NNLO
    assert_allclose(g[2, 0, 1], 2511.568156988, atol=1e-7)
    assert_allclose(g[2, 1, 0], -61.228237020, atol=1e-7)
    assert_allclose(g[2, 1, 1], 612.286143736, atol=1e-7)


def test_guards_unknown_mode_raises():
    nf = 5
    c = Cache(1.234 + 0.0j)

    with pytest.raises(ValueError):
        ad_ut.gamma_ns_qcd(2, PID_NSM_U, c, nf)
