"""This module tests the implemented gamma functions."""

import numpy as np
import pytest

from eko import gamma
from eko.constants import zeta3, zeta4, zeta5


def test_gamma():
    """gamma-wrapper."""
    nf = 3
    np.testing.assert_allclose(gamma.gamma(1, nf), gamma.gamma_qcd_as1())
    np.testing.assert_allclose(gamma.gamma(2, nf), gamma.gamma_qcd_as2(nf))
    np.testing.assert_allclose(gamma.gamma(3, nf), gamma.gamma_qcd_as3(nf))
    np.testing.assert_allclose(gamma.gamma(4, nf), gamma.gamma_qcd_as4(nf))
    with pytest.raises(ValueError):
        gamma.gamma(5, 3)


def test_gamma_qcd_as4_values():
    """Verify 4-loop QCD mass gamma against hep-ph/9703284 Eq. (15)."""
    for nf in (3, 4, 5, 6):
        ref = (
            4603055.0 / 162.0
            + 135680.0 * zeta3 / 27.0
            - 8800.0 * zeta5
            + (
                -91723.0 / 27.0
                - 34192.0 * zeta3 / 9.0
                + 880.0 * zeta4
                + 18400.0 * zeta5 / 9.0
            )
            * nf
            + (5242.0 / 243.0 + 800.0 * zeta3 / 9.0 - 160.0 * zeta4 / 3.0) * nf**2
            + (332.0 / 243.0 + 64.0 * zeta3 / 27.0) * nf**3
        )
        np.testing.assert_allclose(gamma.gamma_qcd_as4(nf), ref, rtol=1e-14)
