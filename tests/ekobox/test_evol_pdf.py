import numpy as np
import pytest
from banana import toy

import eko
from eko import EKO
from eko import basis_rotation as br
from eko.interpolation import XGrid
from ekobox import cards, genpdf
from ekobox import evol_pdf as ev_p


def init_cards():
    op = cards.example.operator()
    op.init = (1.65, 4)
    op.xgrid = XGrid([0.1, 0.5, 1.0])
    op.configs.interpolation_polynomial_degree = 1
    theory = cards.example.theory()
    theory.order = (1, 0)
    return theory, op


def test_evolve_pdfs_run(fake_lhapdf, cd):
    theory, op = init_cards()
    n = "test_evolve_pdfs_run"
    mytmp = fake_lhapdf / "install"
    mytmp.mkdir()
    store_path = mytmp / "test.tar"
    with cd(mytmp):
        ev_p.evolve_pdfs(
            [toy.mkPDF("", 0)], theory, op, install=True, name=n, store_path=store_path
        )
    p = fake_lhapdf / n
    assert p.exists()
    # check dumped eko
    assert store_path.exists()
    assert store_path.is_file()
    with EKO.read(store_path):
        pass


def test_evolve_pdfs_dump_path(fake_lhapdf, cd):
    theory, op = init_cards()
    n = "test_evolve_pdfs_dump_path"
    with cd(fake_lhapdf):
        for bad_path in (fake_lhapdf, fake_lhapdf / "nonexistent.tar"):
            with pytest.raises(ValueError, match="is not a file or couldn't be found"):
                ev_p.evolve_pdfs([toy.mkPDF("", 0)], theory, op, name=n, path=bad_path)


def test_evolve_pdfs_bad_scales(fake_lhapdf, cd):
    """Bad scale configurations."""
    theory, op = init_cards()
    n = "test_evolve_pdfs_bad_scales"
    op = cards.example.operator()
    op.mugrid = [(5.0, 3), (15.0, 4), (10.0, 5), (100.0, 5)]
    with pytest.raises(ValueError, match="is bigger"):
        with cd(fake_lhapdf):
            ev_p.evolve_pdfs([toy.mkPDF("", 0)], theory, op, name=n, path=fake_lhapdf)
    op.mugrid = [(5.0, 3), (10.0, 3), (10.0, 4), (15.0, 4), (10.0, 5)]
    with pytest.raises(ValueError, match="is bigger"):
        with cd(fake_lhapdf):
            ev_p.evolve_pdfs([toy.mkPDF("", 0)], theory, op, name=n, path=fake_lhapdf)


def test_evolve_pdfs_dump_file(fake_lhapdf, cd):
    theory, op = init_cards()
    n = "test_evolve_pdfs_dump_file"
    peko = fake_lhapdf / "anything.tar"
    eko.solve(theory, op, peko)
    assert peko.exists()
    with cd(fake_lhapdf):
        ev_p.evolve_pdfs([toy.mkPDF("", 0)], theory, op, name=n, path=peko)
    p = fake_lhapdf / n
    assert p.exists()


@pytest.mark.parametrize(
    "targetgrid",
    [
        [0.2, 0.5, 1.0],
        [1.0, 0.2, 0.5],
        np.array([0.2, 0.5, 1.0]),
        XGrid([0.2, 0.5, 1.0]),
    ],
    ids=["list", "unsorted", "array", "XGrid"],
)
def test_evolve_pdfs_targetgrid(fake_lhapdf, cd, targetgrid):
    theory, op = init_cards()
    peko = fake_lhapdf / "anything.tar"
    eko.solve(theory, op, peko)
    pdfs = [toy.mkPDF("", 0)]
    with cd(fake_lhapdf):
        ev_p.evolve_pdfs(pdfs, theory, op, name="ref", path=peko)
        ev_p.evolve_pdfs(
            pdfs, theory, op, name="target", path=peko, targetgrid=targetgrid
        )
    ref_info = genpdf.load.load_info_from_file("ref")
    assert (ref_info["XMin"], ref_info["XMax"]) == (0.1, 1.0)
    info = genpdf.load.load_info_from_file("target")
    assert (info["XMin"], info["XMax"]) == (0.2, 1.0)
    ref = genpdf.load.load_blocks_from_file("ref", 0)[1][0]
    block = genpdf.load.load_blocks_from_file("target", 0)[1][0]
    np.testing.assert_allclose(ref["xgrid"], [0.1, 0.5, 1.0])
    np.testing.assert_allclose(block["xgrid"], [0.2, 0.5, 1.0])
    # with degree 1 the interpolation of f(x) is linear in log(x)
    for ref_xf, xf in zip(ref["data"].T, block["data"].T):
        f = np.interp(
            np.log(block["xgrid"]), np.log(ref["xgrid"]), ref_xf / ref["xgrid"]
        )
        np.testing.assert_allclose(xf, f * block["xgrid"], rtol=1e-6, atol=1e-10)


def test_regroup_evolgrid():
    # basic
    i = [(3.0, 3), (4.0, 3)]
    o = ev_p.regroup_evolgrid(i)
    assert len(o.keys()) == 1
    assert 3 in o
    assert len(o[3]) == 2
    # more advanced
    i = [(4.0, 3), (3.0, 3), (4.0, 4), (3.0, 4)]
    o = ev_p.regroup_evolgrid(i)
    assert len(o.keys()) == 2
    assert 3 in o
    assert 4 in o
    assert len(o[3]) == 2
    assert len(o[4]) == 2
    np.testing.assert_allclose(o[3], o[4])
    # messed up
    i = [(4.0, 3), (4.0, 4), (3.0, 4), (3.0, 3), (5.0, 5)]
    o = ev_p.regroup_evolgrid(i)
    assert len(o.keys()) == 3
    assert 3 in o
    assert 4 in o
    assert 5 in o
    assert len(o[3]) == 2
    assert len(o[4]) == 2
    assert len(o[5]) == 1
    np.testing.assert_allclose(o[3], o[4])


def test_collect_blocks():
    xgrid = [0.1, 0.5, 0.1]

    def mk(eps):
        f = {}
        for ep in eps:
            f[ep] = {pid: np.random.rand(len(xgrid)) for pid in br.flavor_basis_pids}
        return f

    # basic
    eps = [(3.0, 3), (4.0, 3)]
    bs = ev_p.collect_blocks(mk(eps), ev_p.regroup_evolgrid(eps), xgrid)
    assert len(bs) == 1
    np.testing.assert_allclose(bs[0]["mu2grid"], (3.0, 4.0))
    # more advanced
    eps = [(4.0, 3), (3.0, 3), (5.0, 4), (3.0, 4)]
    bs = ev_p.collect_blocks(mk(eps), ev_p.regroup_evolgrid(eps), xgrid)
    assert len(bs) == 2
    np.testing.assert_allclose(bs[0]["mu2grid"], (3.0, 4.0))
    np.testing.assert_allclose(bs[1]["mu2grid"], (3.0, 5.0))
