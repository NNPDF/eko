import copy

import numpy as np
import pytest

import eko
from eko import EKO, interpolation
from ekobox import cards, utils


def test_ekos_product(tmp_path):
    # Generating two ekos
    mu01 = 5.0
    mugrid1 = [(1.0, 3), (8.0, 5), (10.0, 5)]
    xgrid = interpolation.XGrid([0.1, 0.5, 1.0])

    theory = cards.example.theory()
    theory.order = (1, 0)

    op1 = cards.example.operator()
    op1.init = (mu01, 5)
    op1.mugrid = mugrid1
    op1.xgrid = xgrid
    op1.configs.interpolation_polynomial_degree = 1

    mu0 = 10.0
    mugrid2 = [(8.0, 5), (10.0, 5), (12.0, 5)]

    op2 = cards.example.operator()
    op2.init = (mu0, 5)
    op2.mugrid = mugrid2
    op2.xgrid = xgrid
    op2.configs.interpolation_polynomial_degree = 1

    op_err = copy.deepcopy(op2)
    op_err.init = (mu01, 5)

    mu2first = (mugrid2[0][0] ** 2, mugrid2[0][1])

    ini_path = tmp_path / "ini.tar"
    eko.solve(theory, op1, path=ini_path)
    fin_path = tmp_path / "fin.tar"
    eko.solve(theory, op2, path=fin_path)
    # Test_error
    fin_err_path = tmp_path / "fin_err.tar"
    eko_fin_err = eko.solve(theory, op_err, path=fin_err_path)
    with EKO.edit(ini_path) as eko_ini:
        with EKO.edit(fin_path) as eko_fin:
            with EKO.read(fin_err_path) as eko_fin_err:
                with pytest.raises(ValueError):
                    _ = utils.ekos_product(eko_ini, eko_fin_err)
                # product is copied
                res_path = tmp_path / "eko_res.tar"
                utils.ekos_product(eko_ini, eko_fin, path=res_path)

                with EKO.read(res_path) as eko_res:
                    assert eko_res.operator_card.mu20 == eko_ini.operator_card.mu20
                    np.testing.assert_allclose(
                        sorted(eko_res.mu2grid)[1:], sorted(eko_fin.mu2grid)
                    )
                    np.testing.assert_allclose(
                        eko_ini[mu2first].operator, eko_res[mu2first].operator
                    )

                    # product overwrites initial
                    utils.ekos_product(eko_ini, eko_fin)

                    np.testing.assert_allclose(
                        sorted(eko_ini.mu2grid)[1:], sorted(eko_fin.mu2grid)
                    )
                    np.testing.assert_allclose(
                        eko_res[mu2first].operator, eko_ini[mu2first].operator
                    )
                    utils.ekos_product(eko_ini, eko_fin)


def test_ekos_product_errors():
    """The error does not depend on the signs of the operators."""

    class FakeEKO(dict):
        """Provide the part of the interface needed for the product."""

        def approx(self, ep, **_kwargs):
            return ep if ep in self else None

    def product_error(ops):
        ini = FakeEKO({(100.0, 5): eko.io.Operator(*ops[0])})
        fin = FakeEKO({(144.0, 5): eko.io.Operator(*ops[1])})
        fin.operator_card = cards.example.operator()
        fin.operator_card.init = (10.0, 5)
        utils.ekos_product(ini, fin)
        return ini[144.0, 5].error

    # (first or second EKO, value or error, ...)
    ops = np.random.default_rng(0).normal(size=(2, 2, 2, 3, 2, 3))
    err = product_error(ops)
    assert (err > 0).all()
    np.testing.assert_allclose(err, product_error(np.abs(ops)))


def test_ekos_product_order(tmp_path, monkeypatch):
    """Two consecutive evolutions have to reproduce the direct one."""
    # just to be faster
    monkeypatch.setenv("EKO_SHARED_KERNEL", "1")
    xgrid = np.concatenate([np.geomspace(1e-3, 0.1, 10)[:-1], np.linspace(0.1, 1, 16)])
    # the singlet kernels at different scales do not commute starting from NLO
    theory = cards.example.theory()
    theory.order = (2, 0)

    def solve(name, start, end):
        op = cards.example.operator()
        op.init = (start, 4)
        op.mugrid = [(end, 4)]
        op.xgrid = interpolation.XGrid(xgrid)
        op.configs.n_integration_cores = 1
        eko.solve(theory, op, path=tmp_path / name)
        return tmp_path / name

    ini, fin = solve("ini.tar", 3.0, 10.0), solve("fin.tar", 10.0, 100.0)
    direct = solve("direct.tar", 3.0, 100.0)
    utils_path = tmp_path / "product.tar"
    ep = (100.0**2, 4)
    with EKO.read(ini) as eko_ini, EKO.read(fin) as eko_fin:
        utils.ekos_product(eko_ini, eko_fin, path=utils_path)
    with EKO.read(utils_path) as product, EKO.read(direct) as reference:
        res, ref = product[ep].operator, reference[ep].operator
    # apply to some smooth PDFs, since single entries depend on the interpolation
    pdfs = np.array([(1 + i) * (1 - xgrid) ** (3 + i % 4) for i in range(14)])
    res, ref = (np.einsum("ajbk,bk", op, pdfs) for op in (res, ref))
    np.testing.assert_allclose(res, ref, atol=5e-3 * np.abs(ref).max())
