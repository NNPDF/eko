import math

import numpy as np

from ekobox import cards


def test_generate_ocard():
    mu0 = 1.65
    mugrid = [(10.0, 6), (100.0, 5)]
    op = cards.example.operator()
    op.init = (mu0, 4)
    op.mugrid = mugrid
    assert len(op.mugrid) == len(mugrid)
    for op_mu, org_mu in zip(op.mugrid, mugrid):
        assert op_mu == org_mu
    np.testing.assert_allclose(op.mu2grid, np.array([mu**2 for mu, _ in mugrid]))
    assert op.configs.interpolation_polynomial_degree == 4
    mugrid1 = [100.0, 5]
    op = cards.example.operator()
    op.init = (mu0, 4)
    op.mugrid = mugrid1
    op.configs.interpolation_polynomial_degree = 2
    op.configs.interpolation_is_log = False
    assert op.mugrid == mugrid1
    assert op.configs.interpolation_polynomial_degree == 2
    assert op.configs.interpolation_is_log is False
    rawo = cards.example.raw_operator()
    assert isinstance(rawo, dict)
    assert op.debug.skip_non_singlet == rawo["debug"]["skip_non_singlet"]


def test_dump_load_op_card(tmp_path, cd):
    mu0 = 1.65
    with cd(tmp_path):
        path1 = tmp_path / "debug_op.yaml"
        path2 = tmp_path / "debug_op_two.yaml"
        op = cards.example.operator()
        op.init = (mu0, 4)
        cards.dump(op.raw, path1)
        cards.dump(op.raw, path2)
        op_loaded = cards.load(path1)
        op_two_loaded = cards.load(path2)
        for key, value in op.raw.items():
            assert value == op_loaded[key] == op_two_loaded[key]


def test_generate_theory_card():
    theory = cards.example.theory()
    assert hasattr(theory, "order")
    assert theory.heavy.masses.t.value == 173.07
    theory.order = (2, 0)
    assert theory.order[0] == 2
    rawt = cards.example.raw_theory()
    assert isinstance(rawt, dict)
    assert theory.heavy.masses.c[0] == rawt["heavy"]["masses"][0][0]


def test_raw_theory_is_independent():
    raw = cards.example.raw_theory()
    raw["order"][0] = 3
    raw["couplings"]["alphas"] = 0.2
    raw["heavy"]["masses"][0][0] = 3.0
    raw["heavy"]["masses_scheme"] = "MSBAR"
    # neither the raw nor the structured card should see the changes
    fresh = cards.example.raw_theory()
    assert fresh["order"] == [1, 0]
    assert fresh["couplings"]["alphas"] == 0.118
    assert fresh["heavy"]["masses"][0][0] == 2.0
    assert fresh["heavy"]["masses_scheme"] == "POLE"
    theory = cards.example.theory()
    assert tuple(theory.order) == (1, 0)
    assert theory.couplings.alphas == 0.118
    assert theory.heavy.masses.c.value == 2.0
    assert theory.heavy.masses_scheme.name == "POLE"


def test_raw_operator_is_independent():
    raw = cards.example.raw_operator()
    raw["mugrid"].append((10.0, 5))
    raw["xgrid"][0] = 5e-8
    raw["configs"]["polarized"] = True
    raw["debug"]["skip_singlet"] = True
    # neither the raw nor the structured card should see the changes
    fresh = cards.example.raw_operator()
    assert fresh["mugrid"] == [(100.0, 5)]
    np.testing.assert_allclose(fresh["xgrid"][0], 1e-7)
    assert fresh["configs"]["polarized"] is False
    assert fresh["debug"]["skip_singlet"] is False
    operator = cards.example.operator()
    assert len(operator.mugrid) == 1
    np.testing.assert_allclose(operator.xgrid.raw[0], 1e-7)
    assert operator.configs.polarized is False
    assert operator.debug.skip_singlet is False


def test_structured_cards_are_independent():
    theory = cards.example.theory()
    theory.couplings.alphas = 0.2
    theory.heavy.masses.c.value = 3.0
    theory.heavy.matching_ratios.c = 2.0
    operator = cards.example.operator()
    operator.mugrid.append((10.0, 5))
    operator.xgrid.raw[0] = 5e-8
    operator.configs.polarized = True
    theory = cards.example.theory()
    assert theory.couplings.alphas == 0.118
    assert theory.heavy.masses.c.value == 2.0
    assert theory.heavy.matching_ratios.c == 1.0
    operator = cards.example.operator()
    assert len(operator.mugrid) == 1
    np.testing.assert_allclose(operator.xgrid.raw[0], 1e-7)
    assert operator.configs.polarized is False


def containsnan(obj) -> bool:
    if isinstance(obj, dict):
        return containsnan(list(obj.values()))
    if isinstance(obj, list):
        return any(containsnan(el) for el in obj)
    if not isinstance(obj, float):
        return False

    return math.isnan(obj)


def test_dump_load_theory_card(tmp_path, cd):
    with cd(tmp_path):
        theory = cards.example.theory()
        theory.order = (3, 0)
        cards.dump(theory.raw, path=tmp_path / "debug_theory.yaml")
        cards.dump(theory.raw, tmp_path / "debug_theory_two.yaml")
        theory_loaded = cards.load("debug_theory.yaml")
        theory_two_loaded = cards.load("debug_theory_two.yaml")
        for key, value in theory.raw.items():
            if containsnan(value):
                continue
            assert value == theory_loaded[key] == theory_two_loaded[key]
