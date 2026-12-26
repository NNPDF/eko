"""Check how the resummed corrections enter, with a stub in place of HELLN.

The library itself is compared to its fast evaluation by
``extras/hell/check_shim.sh``.
"""

import logging
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.linalg import expm

import ekore.anomalous_dimensions.unpolarized.space_like as ad
import ekore.operator_matrix_elements.unpolarized.space_like as ome
from eko import beta, hell, mellin
from eko.evolution_operator import Operator
from eko.evolution_operator.operator_matrix_element import OperatorMatrixElement
from eko.evolution_operator.quad_ker import (
    MatchingMethods,
    QuadKerBase,
    build_ome,
    ome_matrix,
)
from eko.io.runcards import TheoryCard
from eko.io.types import InversionMethod, ScaleVariationsMethod
from eko.kernels import EvoMethods
from eko.kernels import singlet as s
from eko.kernels import singlet_qed as s_qed
from eko.matchings import Segment
from eko.runner.managed import solve
from eko.runner.parts import _evolve_configs, _managers

NF = 4
N = 1.7 + 0.8j
# all different: gg, gq, qg, qq, hg, hq
COEFFS = np.array([1.0, 0.45, 0.3 + 0.1j, 0.12, 0.2 - 0.3j, 0.07])


@pytest.fixture
def fake_dp(monkeypatch):
    """Replace HELLN with a simple function, recording the matching order."""
    orders = []

    def dp(fo, as_phys, n_re, n_im):
        orders.append(fo)
        # HELL has the pole at 0 instead of 1
        return COEFFS * as_phys**2 / complex(n_re, n_im)

    monkeypatch.setattr(hell, "dp", dp)
    return orders


@pytest.mark.parametrize("order", [2, 3, 4])
def test_iterate(order, fake_dp):
    """Solve df/dlnmu2 = (P + Delta P) f step by step."""
    a0, a1, steps = 0.03, 0.02, 4
    gamma = ad.gamma_singlet((order, 0), N, NF, (0,) * 7, True)
    ref = np.eye(2)
    a_steps = np.geomspace(a0, a1, steps + 1)
    for low, high in zip(a_steps[:-1], a_steps[1:]):
        a = (low + high) / 2
        gg, gq, qg, qq = (COEFFS * (4 * np.pi * a) ** 2 / (N - 1))[:4]
        # P = - gamma, in the basis (Sigma, g)
        p = -sum(gamma[i] * a ** (i + 1) for i in range(order))
        p = p + np.array([[qq, qg], [gq, gg]])
        dadlnmu2 = -sum(
            beta.beta_qcd((2 + i, 0), NF) * a ** (i + 2) for i in range(order)
        )
        ref = expm(p / dadlnmu2 * (high - low)) @ ref

    def solve(use_hell):
        return s.dispatcher(
            (order, 0),
            EvoMethods.ITERATE_EXACT,
            gamma,
            a1,
            a0,
            NF,
            steps,
            (10, 0),
            N,
            use_hell,
        )

    np.testing.assert_allclose(solve(True), ref, rtol=1e-10)
    assert set(fake_dp) == {order - 1}
    # and it matters
    assert np.abs(solve(False) / ref - 1).min() > 1e-4


@pytest.mark.parametrize("order", [1, 2, 3])
def test_matching(order, fake_dp):
    a_s = 0.03
    u, logx = 0.6, np.log(1e-3)
    n = mellin.Path(u, logx, True).n

    def matrix(method, use_hell, L=0.0):
        return ome_matrix(
            QuadKerBase(u, True, logx, 100),
            (order, 0),
            a_s,
            NF,
            L,
            1,
            0.0,
            method,
            False,
            False,
            False,
            use_hell,
        )

    forward = build_ome(
        ome.A_singlet((order, 0), n, NF, 0.0, False),
        (order, 0),
        a_s,
        MatchingMethods.FORWARD,
    )
    # basis: g, Sigma, h+
    forward[2, :2] += (COEFFS * (4 * np.pi * a_s) ** 2 / (n - 1))[4:]
    res = matrix(MatchingMethods.FORWARD, True)
    np.testing.assert_allclose(res, forward, rtol=1e-12)
    res = matrix(MatchingMethods.BACKWARD_EXACT, True)
    np.testing.assert_allclose(res @ forward, np.eye(3), atol=1e-10)
    assert set(fake_dp) == {order}
    # unsupported
    with pytest.raises(NotImplementedError, match="expanded"):
        matrix(MatchingMethods.BACKWARD_EXPANDED, True)
    with pytest.raises(NotImplementedError, match="muF = mh"):
        matrix(MatchingMethods.FORWARD, True, 0.5)


def test_configure(monkeypatch, tmp_path):
    monkeypatch.setattr(hell, "_DSO", object())
    monkeypatch.setattr(hell, "_ACTIVE", False)
    with pytest.raises(RuntimeError, match="is required"):
        hell.configure()
    with pytest.raises(RuntimeError, match="does not exist"):
        hell.configure(data=tmp_path / "missing")
    assert not hell.is_active()


def test_stub():
    """Without the library nothing can be computed."""
    with pytest.raises(RuntimeError, match="configure"):
        hell._dp_stub(1, 0.2, 0.5, 0.5)


def test_check_settings():
    for off in (0, None):
        # anything is fine
        assert not hell.check_settings(off, (1, 0), True, True)
    for order in ((2, 0), (3, 0), (4, 0), (3, 2)):
        assert hell.check_settings(1, order, False, False)
    for order in ((1, 0), (1, 1), (5, 0)):
        with pytest.raises(NotImplementedError, match="NLO"):
            hell.check_settings(1, order, False, False)
    for polarized, time_like in ((True, False), (False, True)):
        with pytest.raises(NotImplementedError, match="unpolarized space-like"):
            hell.check_settings(1, (2, 0), polarized, time_like)
    for bad in (2, -1):
        with pytest.raises(ValueError, match="0 or 1"):
            hell.check_settings(bad, (2, 0), False, False)


@pytest.fixture
def resummed_cards(theory_card, operator_card, monkeypatch):
    monkeypatch.setattr(hell, "_ACTIVE", True)
    theory_card.order = (2, 0)
    theory_card.matching_order = (1, 0)
    theory_card.smallx_res = 1
    return SimpleNamespace(theory_card=theory_card, operator_card=operator_card)


def test_solve_refuses(resummed_cards, tmp_path):
    resummed_cards.operator_card.configs.polarized = True
    path = tmp_path / "eko.tar"
    with pytest.raises(NotImplementedError, match="unpolarized"):
        solve(resummed_cards.theory_card, resummed_cards.operator_card, path)
    assert not path.exists()


def test_switch(resummed_cards, monkeypatch):
    def switch():
        op = Operator(
            _evolve_configs(resummed_cards),
            _managers(resummed_cards),
            Segment(10.0, 100.0, 4),
        )
        return op.hell_switch

    assert switch() == np.inf
    monkeypatch.setattr(hell, "_ACTIVE", False)
    with pytest.raises(RuntimeError, match="configure"):
        switch()
    # has to be None and not False, see eko.hell
    resummed_cards.theory_card.smallx_res = 0
    assert switch() is None


def test_backward_needs_exact(resummed_cards):
    def build(is_backward, inversion):
        cfg = dict(_evolve_configs(resummed_cards), backward_inversion=inversion)
        return OperatorMatrixElement(
            cfg, _managers(resummed_cards), 4, 20.0, is_backward, 0.0, False
        )

    for inversion in (None, InversionMethod.EXPANDED):
        with pytest.raises(NotImplementedError, match="exact"):
            build(True, inversion)
        # not needed
        assert build(False, inversion).backward_method is MatchingMethods.FORWARD
    op = build(True, InversionMethod.EXACT)
    assert op.backward_method is MatchingMethods.BACKWARD_EXACT


def test_couplings(resummed_cards, monkeypatch):
    limits = (0.05, 0.35)
    monkeypatch.setattr(
        hell, "_DSO", SimpleNamespace(hell_shim_alphas_limit=lambda i: limits[i])
    )
    hell.check_couplings(4, np.array([0.06, 0.34]) / (4 * np.pi))
    for bad in (0.04, 0.36):
        with pytest.raises(ValueError, match="nf=4 cover only"):
            hell.check_couplings(4, np.array([0.2, bad]) / (4 * np.pi))
    # the couplings are the ones used in the kernels
    managers = _managers(resummed_cards)
    cfg = _evolve_configs(resummed_cards)
    op = Operator(cfg, managers, Segment(10.0, 100.0, 4))
    assert len(op.hell_couplings) == cfg["ev_op_iterations"]
    assert op.a_s[1] < min(op.hell_couplings) < max(op.hell_couplings) < op.a_s[0]
    cfg["backward_inversion"] = None
    ome_op = OperatorMatrixElement(cfg, managers, 4, 20.0, False, 0.0, False)
    np.testing.assert_allclose(ome_op.hell_couplings, [ome_op.a_s])


def test_iterate_limit(fake_dp):
    """The correction is dropped only in the steps above the limit."""
    gamma = ad.gamma_singlet((3, 0), N, NF, (0,) * 7, True)
    a_steps = np.geomspace(0.03, 0.02, 5)

    def solve_(a0, a1, steps, limit):
        return s.dispatcher(
            (3, 0),
            EvoMethods.ITERATE_EXACT,
            gamma,
            a1,
            a0,
            NF,
            steps,
            (10, 0),
            N,
            limit,
        )

    whole = solve_(0.03, 0.02, 4, a_steps[2])
    # two segments: fixed order and resummed
    low = solve_(0.03, a_steps[2], 2, None)
    high = solve_(a_steps[2], 0.02, 2, np.inf)
    np.testing.assert_allclose(whole, high @ low, rtol=1e-12)
    # the limits
    np.testing.assert_array_equal(
        solve_(0.03, 0.02, 4, 0.03), solve_(0.03, 0.02, 4, np.inf)
    )
    np.testing.assert_array_equal(
        solve_(0.03, 0.02, 4, 0.02), solve_(0.03, 0.02, 4, None)
    )


def test_iterate_limit_qed(fake_dp):
    gamma = np.zeros((3, 2, 4, 4), dtype=complex)
    gamma[1, 0] = np.diag([1.0, 0.5, 0.7, 0.3])
    gamma[0, 1] = np.full((4, 4), 0.1)
    a_s = np.geomspace(0.03, 0.02, 5)
    a_half = np.stack([(a_s[1:] + a_s[:-1]) / 2, np.full(4, 6e-4)], axis=1)

    def solve_(sl, limit):
        return s_qed.dispatcher(
            (2, 1),
            EvoMethods.ITERATE_EXACT,
            gamma,
            a_s[sl.start : sl.stop + 1],
            a_half[sl],
            NF,
            sl.stop - sl.start,
            (10, 0),
            N,
            limit,
        )

    whole = solve_(slice(0, 4), a_s[2])
    split = solve_(slice(2, 4), np.inf) @ solve_(slice(0, 2), None)
    np.testing.assert_allclose(whole, split, rtol=1e-12)
    assert np.abs(whole - solve_(slice(0, 4), np.inf)).max() > 1e-6


def test_check_fallback():
    assert hell.check_fallback(None) == {}
    assert hell.check_fallback([(2.0, 4), (5.0, 5)]) == {4: 4.0, 5: 25.0}
    with pytest.raises(ValueError, match="twice"):
        hell.check_fallback([(2.0, 4), (5.0, 4)])
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="invalid scale"):
            hell.check_fallback([(bad, 4)])


@pytest.fixture
def tables(monkeypatch):
    limits = (0.05, 0.35)
    monkeypatch.setattr(
        hell, "_DSO", SimpleNamespace(hell_shim_alphas_limit=lambda i: limits[i])
    )


def test_couplings_fallback(tables):
    def check(alphas, fallback):
        return hell.check_couplings(
            4, np.array(alphas) / (4 * np.pi), fallback / (4 * np.pi)
        )

    assert check([0.2, 0.34], 0.3) == 0
    assert check([0.2, 0.34, 0.36, 0.5], 0.3) == 2
    # above the tables, but also above the scale
    with pytest.raises(ValueError, match="only for alpha_s >= 0.4"):
        check([0.2, 0.36], 0.4)
    # never below the tables
    with pytest.raises(ValueError, match="cover only"):
        check([0.04, 0.2], 0.3)
    for fallback in (0.3, np.nan):
        with pytest.raises(ValueError, match="cover only"):
            check([0.2, np.nan], fallback)


@pytest.mark.parametrize("method", [None, "exponentiated", "expanded"])
@pytest.mark.parametrize("xif", [0.7, 1.0, 1.4])
def test_fallback_scale(xif, method, resummed_cards, tables):
    """Couplings are accepted only for scales below the given one."""
    mu2 = 4.0
    resummed_cards.theory_card.xif = xif
    resummed_cards.theory_card.smallx_fixed_order_below = [(np.sqrt(mu2), 4)]
    if method is not None:
        method = ScaleVariationsMethod[method.upper()]
    resummed_cards.operator_card.configs.scvar_method = method
    cfg, managers = _evolve_configs(resummed_cards), _managers(resummed_cards)
    above = Operator(cfg, managers, Segment(1.001 * mu2, 50.0, 4))
    assert max(above.a_s) < above.hell_fallback
    below = Operator(cfg, managers, Segment(mu2, 0.5 * mu2, 4))
    # otherwise less is allowed than possible
    if method is ScaleVariationsMethod.EXPONENTIATED or xif == 1.0:
        assert min(below.a_s) >= below.hell_fallback * (1 - 1e-12)
    assert below.hell_switch == hell.a_s_max()
    # other flavors and matching
    assert Operator(cfg, managers, Segment(10.0, 50.0, 5)).hell_switch == np.inf
    cfg["backward_inversion"] = None
    ome_op = OperatorMatrixElement(cfg, managers, 4, 20.0, False, 0.0, False)
    assert ome_op.hell_switch == np.inf


def test_solve_checks_fallback(resummed_cards, tmp_path):
    resummed_cards.theory_card.smallx_fixed_order_below = [(-1.0, 4)]
    path = tmp_path / "eko.tar"
    with pytest.raises(ValueError, match="invalid scale"):
        solve(resummed_cards.theory_card, resummed_cards.operator_card, path)
    assert not path.exists()


def test_card_fallback(theory_card):
    """The points survive the serialization, and are optional in old files."""
    theory_card.smallx_fixed_order_below = [(1.65, 4), (4.92, 5)]
    raw = yaml.safe_load(yaml.safe_dump(theory_card.raw))
    new = TheoryCard.from_dict(raw)
    assert hell.check_fallback(new.smallx_fixed_order_below) == {
        4: 1.65**2,
        5: 4.92**2,
    }
    del raw["smallx_fixed_order_below"]
    assert TheoryCard.from_dict(raw).smallx_fixed_order_below is None


def test_worker(monkeypatch):
    calls = []
    monkeypatch.setattr(hell, "configure", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(hell, "init_nf", calls.append)
    settings = {"shim": "lib.so", "data": "tables", "damping": (2, 4)}
    monkeypatch.setattr(hell, "_SETTINGS", settings)
    args = hell.worker_args(5)
    # inherited
    monkeypatch.setattr(hell, "_ACTIVE", True)
    hell.init_worker(*args)
    assert not calls
    # new process
    monkeypatch.setattr(hell, "_ACTIVE", False)
    hell.init_worker(*args)
    assert calls == [settings, 5]


def test_warn_n3lo_scheme(caplog):
    with caplog.at_level(logging.WARNING, logger="eko.hell"):
        hell.warn_n3lo_scheme((3, 0), (2, 0))
        assert not caplog.records
        hell.warn_n3lo_scheme((4, 0), (3, 0))
        assert len(caplog.records) == 1
        assert "Q0MSbar" in caplog.text


def test_card_positional(theory_card):
    """The switch does not change the position of the older arguments."""
    t = theory_card
    new = TheoryCard(
        (3, 0), t.couplings, t.heavy, t.xif, t.n3lo_ad_variation, True, (1, 0)
    )
    assert new.matching_order == (1, 0)
    assert new.smallx_res == 0


FAKE_SHIM = """
static double v;
int hell_shim_load(const char* p, int a, int b) { return 0; }
int hell_shim_init_nf(int nf) { return 0; }
double hell_shim_alphas_limit(int i) { return i; }
int hell_shim_dp(int fo, double as, double re, double im) { v = as * as; return 0; }
double hell_shim_get(int i, int im) { return im ? 0. : v; }
"""

FAKE_RUN = """
import sys
import numpy as np
from eko import hell
from eko.kernels import singlet
use_hell = None
if len(sys.argv) > 1:
    hell.configure(shim=sys.argv[1], data=sys.argv[2])
    use_hell = np.inf
gamma = np.array([[[1.0, 0.2], [0.3, 2.0]]] * 2, dtype=complex)
res = singlet.eko_iterate(gamma, 0.02, 0.03, [8.0, 50.0], (2, 0), 3, 2 + 1j, 4, use_hell)
print(repr(complex(res.sum())))
"""


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_shared_cache(tmp_path):
    """Compiled kernels with and without resummation do not get mixed up."""
    (tmp_path / "shim.c").write_text(FAKE_SHIM)
    shim = tmp_path / "shim.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", shim, tmp_path / "shim.c"], check=True
    )
    env = {k: v for k, v in os.environ.items() if k != "EKO_HELL_SHIM"}
    env.update(NUMBA_DISABLE_JIT="0", NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)

    def run(*args):
        cmd = [sys.executable, "-c", FAKE_RUN, *map(str, args)]
        res = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        return complex(res.stdout.strip().split("\n")[-1])

    fixed_order = run()
    resummed = run(shim, tmp_path)
    assert np.isfinite(resummed)
    assert abs(resummed / fixed_order - 1) > 1e-3
    # now everything comes from the cache
    assert run() == fixed_order
    assert run(shim, tmp_path) == resummed
