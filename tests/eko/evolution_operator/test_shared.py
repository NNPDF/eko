"""Check the shared-kernel integration against the default one."""

import numpy as np
import pytest
from scipy import integrate

from eko import interpolation
from eko.evolution_operator import Operator, shared, shared_kernel_enabled
from eko.evolution_operator.operator_matrix_element import OperatorMatrixElement
from eko.evolution_operator.quad_ker import select_ome_element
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
        monkeypatch.setenv("EKO_SHARED_KERNEL", "0")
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
        dict(order=(4, 0), method="iterate-exact", ev_op_iterations=2),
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


@pytest.mark.parametrize("log", [True, False])
def test_many_areas(log, theory_card, operator_card, monkeypatch):
    # more areas than those kept in memory at the same time
    operator_card.xgrid = interpolation.XGrid(np.linspace(0.05, 1.0, 16), log=log)
    op = make(
        Operator,
        theory_card,
        operator_card,
        dict(order=(1, 0)),
        Segment(10.0, 100.0, 4),
    )
    n_areas = len(op.int_disp.xgrid) - 1
    slots = shared.basis_arrays(op.int_disp)[0].shape[1] + 2
    assert n_areas > 2 * slots
    compare(op, monkeypatch, points=[0, 7])


def test_pool(theory_card, operator_card, monkeypatch):
    """The parallel computation starts with a warm-up in the parent process."""
    operator_card.xgrid = interpolation.XGrid([0.1, 0.4, 0.7, 1.0])
    res = {}
    for shared_kernel in "01":
        monkeypatch.setenv("EKO_SHARED_KERNEL", shared_kernel)
        op = make(
            Operator,
            theory_card,
            operator_card,
            dict(order=(1, 0), n_integration_cores=2),
            Segment(10.0, 100.0, 4),
        )
        op.compute()
        res[shared_kernel] = op.op_members
    assert list(res["0"]) == list(res["1"])
    for label, member in res["0"].items():
        np.testing.assert_allclose(
            res["1"][label].value, member.value, rtol=1e-9, atol=1e-11
        )


def test_switch(monkeypatch):
    monkeypatch.delenv("EKO_SHARED_KERNEL", raising=False)
    assert shared_kernel_enabled()
    monkeypatch.setenv("EKO_SHARED_KERNEL", "1")
    assert shared_kernel_enabled()
    monkeypatch.setenv("EKO_SHARED_KERNEL", "0")
    assert not shared_kernel_enabled()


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


def test_matching_time_like(theory_card, operator_card, monkeypatch):
    configs = dict(matching_order=(1, 0), backward_inversion=None, time_like=True)
    args = (configs, 3, 10.0, False, 0.0, False)
    compare(make(OperatorMatrixElement, theory_card, operator_card, *args), monkeypatch)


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


def test_select_ome_element():
    ker = np.arange(9).reshape(3, 3) + 0j
    for modes in ((21, 100, 90), (200, 91)):
        for i, mode0 in enumerate(modes):
            for j, mode1 in enumerate(modes):
                assert select_ome_element(ker, mode0, mode1) == ker[i, j]
    # unknown or from the other sector
    for modes in ((21, 22), (22, 21), (21, 200), (100, 91), (200, 100), (91, 90)):
        with pytest.raises(ValueError, match="sector"):
            select_ome_element(ker, *modes)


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


def _noise(x):
    """Reproducible noise, on which no integration can converge."""
    return np.random.default_rng(int(x * 2**60)).normal()


INTEGRANDS = {
    "smooth": lambda x, c, w: np.exp(-c * x),
    "oscillating": lambda x, c, w: np.cos(w * x),
    "algebraic": lambda x, c, w: (abs(x - c) + 1e-300) ** (-0.9 * c),
    "logarithmic": lambda x, c, w: np.log(abs(x - c) + 1e-300),
    "peak": lambda x, c, w: 1.0 / ((x - c) ** 2 + 1.0 / w**2),
    "step": lambda x, c, w: np.sign(x - c),
    "irregular": lambda x, c, w: np.sin(1.0 / (abs(x - c) + 1.0 / w)),
    "noise": lambda x, c, w: _noise(x),
    # roundoff is detected while extrapolating
    "singular and noise": lambda x, c, w: (
        (abs(x - c) + 1e-300) ** (-0.9 * c) * (1.0 + 1e-3 / w * _noise(x))
    ),
    "smooth and noise": lambda x, c, w: np.exp(x) + 10.0 / w * _noise(x),
}


@pytest.mark.parametrize("name", INTEGRANDS)
def test_qags(name, monkeypatch):
    """Compare with QUADPACK, including all the ways not to converge."""

    def trivial_basis(tree, iv, j, *_args):
        tree.basis_id[iv] = j
        tree.basis[iv] = 1.0
        tree.basis_nonzero[iv] = True

    # needs numba to be disabled, as in all tests
    monkeypatch.setattr(shared, "compute_basis", trivial_basis)
    basis = (np.zeros((1, 1, 3)), np.array([1]), np.array([[[0, 1]]]))
    rng = np.random.default_rng(1)
    for _ in range(25):
        c = rng.uniform()
        w = 10 ** rng.uniform(0, 4)
        limit = int(rng.choice([2, 5, 10, 50, 100]))
        epsabs = rng.choice([1e-12, 1e-3])
        epsrel = rng.choice([1e-5, 1e-10])
        interval = (rng.choice([0.0, 0.5]), 0.95)

        def f(x, c=c, w=w):
            return INTEGRANDS[name](x, c, w)

        ref = integrate.quad(
            f, *interval, epsabs=epsabs, epsrel=epsrel, limit=limit, full_output=1
        )
        res, _ = shared.integrate_labels(
            [(lambda us, f=f: np.array([[f(u)] for u in us], dtype=complex), 1)],
            basis,
            -1.0,
            True,
            True,
            interval,
            (epsabs, epsrel, limit),
        )
        np.testing.assert_allclose(res[0, 0], ref[:2], rtol=1e-12, err_msg=f"{c} {w}")
