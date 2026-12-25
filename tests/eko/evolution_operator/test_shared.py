"""Check the shared-kernel integration against the default one."""

import numpy as np
import pytest
from scipy import integrate

from eko import interpolation
from eko.evolution_operator import Operator, shared
from eko.evolution_operator.operator_matrix_element import OperatorMatrixElement
from eko.io.types import InversionMethod, ScaleVariationsMethod
from eko.matchings import Segment
from eko.runner.parts import _evolve_configs, _managers


class FakeEKO:
    def __init__(self, theory_card, operator_card):
        self.theory_card = theory_card
        self.operator_card = operator_card


def compare(op, monkeypatch, points=(2,)):
    """Compare all integrals at the given output points."""
    logxs = np.log(op.int_disp.xgrid.raw)
    for k in points:
        monkeypatch.delenv("EKO_SHARED_KERNEL", raising=False)
        default = op.run_op_integration((k, logxs[k]))
        monkeypatch.setenv("EKO_SHARED_KERNEL", "1")
        new = op.run_op_integration((k, logxs[k]))
        assert len(default) == len(new)
        for a, b in zip(default, new):
            assert list(a) == list(b)
            for label in a:
                np.testing.assert_allclose(
                    b[label][0], a[label][0], rtol=1e-9, atol=1e-11, err_msg=str(label)
                )
                # only the size of the error matters
                np.testing.assert_allclose(
                    b[label][1], a[label][1], rtol=1e-2, atol=1e-11
                )


def make(cls, theory_card, operator_card, configs, *args):
    eko = FakeEKO(theory_card, operator_card)
    cfg = {**_evolve_configs(eko), **configs}
    return cls(cfg, _managers(eko), *args)


@pytest.mark.parametrize(
    "configs",
    [
        dict(order=(1, 0)),
        dict(order=(3, 0), method="iterate-exact", ev_op_iterations=2),
        dict(
            order=(3, 0),
            method="iterate-exact",
            ev_op_iterations=2,
            ModSV=ScaleVariationsMethod.EXPANDED,
            xif2=2.0,
        ),
        dict(
            order=(2, 0),
            method="truncated",
            ModSV=ScaleVariationsMethod.EXPONENTIATED,
            xif2=2.0,
        ),
        dict(order=(2, 0), polarized=True),
        dict(order=(2, 0), time_like=True),
        dict(order=(2, 0), debug_skip_singlet=True),
        dict(order=(2, 0), debug_skip_non_singlet=True),
        dict(order=(1, 1), method="iterate-exact", ev_op_iterations=2),
    ],
    ids=str,
)
def test_evolution(configs, theory_card, operator_card, monkeypatch):
    theory_card.order = configs["order"]
    if configs["order"][1] > 0:
        theory_card.couplings.alphaem = 0.007496
    op = make(Operator, theory_card, operator_card, configs, Segment(10.0, 100.0, 4))
    # the last point is trivial, but has one basis function less
    compare(op, monkeypatch, points=[2, 3])


@pytest.mark.parametrize("log", [True, False])
def test_small_x(log, theory_card, operator_card, monkeypatch):
    # here many subdivisions and the extrapolation are needed
    operator_card.xgrid = interpolation.XGrid([1e-5, 1e-2, 0.3, 1.0], log=log)
    op = make(
        Operator,
        theory_card,
        operator_card,
        dict(order=(1, 0), debug_skip_singlet=True),
        Segment(10.0, 1e4, 4),
    )
    compare(op, monkeypatch, points=[0])


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("log", [0.0, 0.5])
def test_matching(backward, log, theory_card, operator_card, monkeypatch):
    configs = dict(matching_order=(2, 0), backward_inversion=InversionMethod.EXACT)
    op = make(
        OperatorMatrixElement,
        theory_card,
        operator_card,
        configs,
        3,
        10.0,
        backward,
        log,
        False,
    )
    compare(op, monkeypatch)


def test_groups(theory_card, operator_card):
    op = make(
        Operator,
        theory_card,
        operator_card,
        dict(order=(3, 0)),
        Segment(10.0, 100.0, 4),
    )
    groups = op.label_groups()
    # a singlet matrix and three independent non-singlet kernels
    assert [len(g) for g in groups[True]] == [4]
    assert [len(g) for g in groups[False]] == [1, 1, 1]


def test_grow():
    tree = shared.allocate(2, 3, 4, 5)
    tree.b[1] = 1.0
    tree.edge_id[1, 2] = 7
    new = shared.grow(tree)
    for old_field, new_field in zip(tree, new):
        assert new_field.shape == (4, *old_field.shape[1:])
        np.testing.assert_equal(new_field[:2], old_field)
        assert new_field.dtype == old_field.dtype
    assert (new.edge_id[2:] == -1).all()


@pytest.mark.parametrize(
    "f", [np.exp, lambda x: np.cos(40 * x), lambda x: abs(x - 0.6) ** -0.4]
)
def test_qk21(f):
    # limit=1 applies the rule only once
    ref = integrate.quad(f, 0.5, 0.95, limit=1, full_output=1)
    nodes = shared.interval_nodes(0.5, 0.95)
    res = shared.qk21(np.array([f(u) for u in nodes]), 0.5, 0.95)
    np.testing.assert_allclose(res[:2], ref[:2], rtol=1e-12)
