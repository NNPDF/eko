from types import SimpleNamespace

import numpy as np

from eko import basis_rotation as br
from eko.io import Operator
from ekobox import apply
from tests.conftest import EKOFactory


def test_apply(eko_factory: EKOFactory, fake_pdf):
    eko = eko_factory.get()
    ep_out = eko.evolgrid[0]
    # base application
    pdfs, _errors = apply.apply_pdf(eko, fake_pdf)
    assert len(pdfs) == len(eko.evolgrid)
    ep_pdfs = pdfs[ep_out]
    assert list(ep_pdfs.keys()) == list(br.flavor_basis_pids)
    # rotate to target_grid
    for target_grid in ([0.75], [0.5, 0.6, 0.7]):
        pdfs, _errors = apply.apply_pdf(eko, fake_pdf, target_grid)
        ep_pdfs = pdfs[ep_out]
        assert list(ep_pdfs.keys()) == list(br.flavor_basis_pids)
        assert len(ep_pdfs[21]) == len(target_grid)
    # rotate flavor
    pdfs, _errors = apply.apply_pdf(eko, fake_pdf, rotate_to_evolution_basis=True)
    ep_pdfs = pdfs[ep_out]
    assert list(ep_pdfs.keys()) == list(br.evol_basis_pids)


def test_apply_grids(eko_factory: EKOFactory):
    eko = eko_factory.get()
    # since everything is random, we can only test the tensor shapes here
    input_grids = np.random.rand(3, len(br.flavor_basis_pids), len(eko.xgrid))
    pdfs, _errors = apply.apply_grids(eko, input_grids)
    for _ep, res in pdfs.items():
        assert res.shape == input_grids.shape


def test_errors(eko_factory: EKOFactory, fake_pdf):
    """Errors do not depend on signs."""
    base = eko_factory.get()
    ep = base.evolgrid[0]
    shape = base[ep].operator.shape
    rng = np.random.default_rng(0)
    err = rng.normal(size=shape)
    # the operators in the factory do not have errors
    eko = SimpleNamespace(
        theory_card=base.theory_card,
        operator_card=base.operator_card,
        xgrid=base.xgrid,
        mu20=base.mu20,
        items=lambda: [(ep, Operator(rng.normal(size=shape), err))],
    )
    grids = rng.normal(size=(3, *shape[2:]))
    _pdfs, errors = apply.apply_grids(eko, grids)
    ref = np.einsum("ajbk,rbk->raj", np.abs(err), np.abs(grids))
    np.testing.assert_allclose(errors[ep], ref)
    # flavor rotation and interpolation have negative weights
    _pdfs, errors = apply.apply_pdf(
        eko, fake_pdf, [0.15, 0.6, 0.7], rotate_to_evolution_basis=True
    )
    assert all((e >= 0).all() for e in errors[ep].values())
