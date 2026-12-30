import math

import numpy as np
import pytest
import yaml

from eko.quantities.heavy_quarks import QuarkMassRef, QuarkMassScheme
from eko.runner import commons
from ekobox import cards, info_file


def test_build():
    theory = cards.example.theory()
    theory.order = (2, 0)
    theory.couplings.alphas = 0.2
    op = cards.example.operator()
    op.init = (1.0, 3)
    op.mugrid = [(10.0, 5), (100.0, 5)]
    info = info_file.build(
        theory, op, 4, info_update={"SetDesc": "Prova", "NewArg": 15.3, "MTop": 1.0}
    )
    assert info["AlphaS_MZ"] == 0.2
    assert info["SetDesc"] == "Prova"
    assert info["NewArg"] == 15.3
    assert info["NumMembers"] == 4
    assert info["MTop"] == theory.heavy.masses.t.value
    np.testing.assert_allclose(info["QMin"], math.sqrt(op.mu2grid[0]), rtol=1e-5)
    assert info["XMin"] == op.xgrid.raw[0]
    assert info["XMax"] == op.xgrid.raw[-1] == 1.0


def test_build_numpy_scalars():
    """NumPy scalars in the cards should not end up in the info file."""
    op = cards.example.operator()
    op.mugrid = [(np.float64(10.0), np.int64(5))]
    info = info_file.build(cards.example.theory(), op, 1, info_update={})
    assert yaml.safe_load(yaml.safe_dump(info)) == info


def test_build_alphas_good():
    """Good configurations."""
    theory = cards.example.theory()
    theory.order = (2, 0)
    theory.couplings.alphas = 0.2
    op = cards.example.operator()
    op.mu0 = 1.0
    # base case
    op.mugrid = [(100.0, 5), (10.0, 5)]
    info = info_file.build_alphas(theory, op)
    assert len(info["AlphaS_Vals"]) == 2
    np.testing.assert_allclose(info["AlphaS_Qs"], [10.0, 100.0])
    # several nf
    op.mugrid = [(5.0, 4), (10.0, 5), (1.0, 3), (5.0, 3), (10.0, 5), (100.0, 5)]
    info = info_file.build_alphas(theory, op)
    assert len(info["AlphaS_Vals"]) == 6
    np.testing.assert_allclose(info["AlphaS_Qs"], [1.0, 5.0, 5.0, 10.0, 10.0, 100.0])
    # several nf with gap
    op.mugrid = [(1.0, 3), (10.0, 3), (10.0, 5), (100.0, 5)]
    info = info_file.build_alphas(theory, op)
    assert len(info["AlphaS_Vals"]) == 4
    np.testing.assert_allclose(info["AlphaS_Qs"], [1.0, 10.0, 10.0, 100.0])


@pytest.mark.parametrize(
    "scheme, masses",
    [
        (QuarkMassScheme.POLE, [(1.51, np.nan), (4.92, np.nan), (172.5, np.nan)]),
        (QuarkMassScheme.MSBAR, [(1.27, 1.27), (4.18, 4.18), (162.0, 162.0)]),
        (QuarkMassScheme.MSBAR, [(0.986, 3.0), (3.61, 10.0), (162.0, 162.0)]),
    ],
    ids=["pole", "msbar-at-mass", "msbar-running"],
)
def test_build_alphas_mass_scheme(scheme, masses):
    """The strong coupling has to be the one used in the evolution."""
    theory = cards.example.theory()
    theory.order = (3, 0)
    theory.heavy.masses_scheme = scheme
    for quark, mass in zip("cbt", masses):
        setattr(theory.heavy.masses, quark, QuarkMassRef(mass))
    op = cards.example.operator()
    op.mugrid = [(1.2, 3), (3.0, 4), (10.0, 5), (500.0, 6)]
    info = info_file.build_alphas(theory, op)
    sc = commons.couplings(theory, op)
    ref = [4.0 * np.pi * sc.a_s(mu**2, nf_to=nf) for mu, nf in op.mugrid]
    np.testing.assert_allclose(info["AlphaS_Vals"], ref)
