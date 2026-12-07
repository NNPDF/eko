"""This module tests the implemented beta functions and the value of alpha_s
for different orders."""

import copy
import enum

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eko.beta import beta_qcd, beta_qed
from eko.couplings import Couplings, compute_matching_coeffs_up, couplings_mod_ev
from eko.io.types import EvolutionMethod
from eko.quantities.couplings import CouplingEvolutionMethod, CouplingsInfo
from eko.quantities.heavy_quarks import MatchingScales, QuarkMassScheme

masses = [m**2 for m in (2.0, 4.5, 175.0)]


class FakeEM(enum.Enum):
    BLUB = "blub"


def test_couplings_mod_ev():
    assert (
        couplings_mod_ev(EvolutionMethod.ITERATE_EXACT) == CouplingEvolutionMethod.EXACT
    )
    assert (
        couplings_mod_ev(EvolutionMethod.TRUNCATED) == CouplingEvolutionMethod.EXPANDED
    )
    with pytest.raises(ValueError, match="BLUB"):
        couplings_mod_ev(FakeEM.BLUB)


def test_compute_matching_coeffs_up():
    for mass_scheme in ["MSBAR", "POLE"]:
        for nf in [3, 4, 5]:
            c = compute_matching_coeffs_up(mass_scheme, nf)
            # has to be quasi triangular
            np.testing.assert_allclose(c[0, :], 0.0)
            for k in range(1, 3 + 1):
                np.testing.assert_allclose(
                    c[k, (k + 1) :],
                    0.0,
                    err_msg=f"mass_scheme={mass_scheme},nf={nf},k={k}",
                )


class TestCouplings:
    def test_init(self):
        alpharef = (0.118, 0.00781)
        muref = 91.0
        couplings = CouplingsInfo.from_dict(
            dict(
                alphas=alpharef[0],
                alphaem=alpharef[1],
                ref=(muref, 5),
            )
        )
        order = (1, 0)
        evmod = CouplingEvolutionMethod.EXACT
        # create
        sc = Couplings(
            couplings,
            order,
            evmod,
            masses,
            hqm_scheme=QuarkMassScheme.POLE,
            thresholds_ratios=[1.0, 1.0, 1.0],
        )
        assert sc.mu2_ref == muref**2
        assert sc.a_ref[0] == alpharef[0] / 4.0 / np.pi
        assert sc.a(muref**2)[0] == alpharef[0] / (4.0 * np.pi)
        assert sc.a_ref[1] == alpharef[1] / 4.0 / np.pi

        # errors
        with pytest.raises(ValueError):
            coup1 = copy.deepcopy(couplings)
            coup1.alphas = 0
            Couplings(
                coup1,
                order,
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )
        with pytest.raises(NotImplementedError):
            Couplings(
                couplings,
                (0, 2),
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=MatchingScales([1.0, 1.0, 1.0]),
            )
        with pytest.raises(ValueError):
            coup2 = copy.deepcopy(couplings)
            coup2.alphaem = 0
            Couplings(
                coup2,
                order,
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )
        with pytest.raises(ValueError):
            coup3 = copy.deepcopy(couplings)
            coup3.ref = (0.0, 5)
            Couplings(
                coup3,
                order,
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )
        with pytest.raises(NotImplementedError):
            Couplings(
                couplings,
                (6, 0),
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )
        with pytest.raises(NotImplementedError):
            Couplings(
                couplings,
                (1, 3),
                evmod,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )
        with pytest.raises(ValueError):
            Couplings(
                couplings,
                (2, 0),
                FakeEM.BLUB,
                masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[1.0, 1.0, 1.0],
            )

    def test_ref(self):
        # prepare
        thresh_setups = [
            (np.inf, np.inf, np.inf),
            (0, np.inf, np.inf),
            (2, 4, 175),
        ]
        nfrefs = (3, 4, 5)
        alpharef = (0.118, 0.00781)
        muref = 91.0
        for thresh_setup, nfref in zip(thresh_setups, nfrefs):
            couplings = CouplingsInfo.from_dict(
                dict(
                    alphas=alpharef[0],
                    alphaem=alpharef[1],
                    ref=(muref, nfref),
                )
            )
            for order_s in [1, 2, 3, 4]:
                for order_em in [0, 1, 2]:
                    for evmod in CouplingEvolutionMethod:
                        # if order_em == 1 and method == "expanded" and order_s != 0:
                        #    continue
                        # create
                        sc = Couplings(
                            couplings,
                            (order_s, order_em),
                            evmod,
                            masses,
                            hqm_scheme=QuarkMassScheme.POLE,
                            thresholds_ratios=thresh_setup,
                        )
                        np.testing.assert_approx_equal(
                            sc.a(muref**2)[0], alpharef[0] / 4.0 / np.pi
                        )
                        np.testing.assert_approx_equal(
                            sc.a(muref**2)[1], alpharef[1] / 4.0 / np.pi
                        )

    def test_ref_copy_e841b0dfdee2f31d9ccc1ecee4d9d1a6f6624313(self):
        """Reference settings are an array with QED, but were not copied."""
        thresh_setup = (1.51, 4.75, 175.0)
        alpharef = np.array([0.35, 0.00781])
        muref = 2.0
        couplings = CouplingsInfo.from_dict(
            dict(
                alphas=alpharef[0],
                alphaem=alpharef[1],
                ref=(muref, 3),  # reference nf is needed to force the matching
            )
        )
        sc = Couplings(
            couplings,
            (4, 0),
            method=CouplingEvolutionMethod.EXACT,
            masses=masses,
            hqm_scheme=QuarkMassScheme.POLE,
            thresholds_ratios=thresh_setup,
        )
        np.testing.assert_allclose(sc.a_ref, np.array(alpharef) / (4.0 * np.pi))
        # force matching
        sc.a_s(2.0, nf_to=4)
        # of course the object should not have changed!
        np.testing.assert_allclose(sc.a_ref, np.array(alpharef) / (4.0 * np.pi))

    def test_exact(self):
        # prepare
        thresh_setups = [
            (np.inf, np.inf, np.inf),
            (0, np.inf, np.inf),
            (2, 4, 175),
        ]
        nfrefs = (3, 4, 5)
        alpharef = np.array([0.118, 0.00781])
        muref = 91.0
        for thresh_setup, nfref in zip(thresh_setups, nfrefs):
            for qcd in range(1, 4 + 1):
                for qed in range(2 + 1):
                    for em_running in [
                        True,
                        False,
                    ]:  # testing both running and fixed alpha
                        pto = (qcd, qed)
                        couplings = CouplingsInfo.from_dict(
                            dict(
                                alphas=alpharef[0],
                                alphaem=alpharef[1],
                                ref=(muref, nfref),
                                em_running=em_running,
                            )
                        )
                        sc_expanded = Couplings(
                            couplings,
                            pto,
                            method=CouplingEvolutionMethod.EXPANDED,
                            masses=masses,
                            hqm_scheme=QuarkMassScheme.POLE,
                            thresholds_ratios=thresh_setup,
                        )
                        sc_exact = Couplings(
                            couplings,
                            pto,
                            method=CouplingEvolutionMethod.EXACT,
                            masses=masses,
                            hqm_scheme=QuarkMassScheme.POLE,
                            thresholds_ratios=thresh_setup,
                        )
                        if pto in [(1, 0), (1, 1), (1, 2)]:
                            precisions = (5e-4, 5e-4)
                        else:
                            precisions = (5e-3, 5e-4)
                        for q2 in [1, 1e1, 1e2, 1e3, 1e4]:
                            # At LO (either QCD or QED LO) the exact and expanded
                            # solutions coincide, while beyond LO they don't.
                            # Therefore if the path is too long they start being different.
                            if q2 in [1, 1e1] and pto not in [(1, 0), (0, 1)]:
                                continue
                            np.testing.assert_allclose(
                                sc_expanded.a(q2)[0],
                                sc_exact.a(q2)[0],
                                rtol=precisions[0],
                            )
                            np.testing.assert_allclose(
                                sc_expanded.a(q2)[1],
                                sc_exact.a(q2)[1],
                                rtol=precisions[1],
                            )
                            if not em_running or qed == 0:
                                np.testing.assert_allclose(
                                    sc_expanded.a_em(q2),
                                    alpharef[1] / (4 * np.pi),
                                    rtol=1e-10,
                                )
                                np.testing.assert_allclose(
                                    sc_exact.a_em(q2),
                                    alpharef[1] / (4 * np.pi),
                                    rtol=1e-10,
                                )

    def benchmark_expanded_n3lo(self):
        """test N3LO - NNLO expansion with some reference value from Mathematica"""
        Q2 = 100**2
        # use a big alpha_s to enlarge the difference
        alpharef = np.array([0.9, 0.00781])
        muref = 90.0
        couplings = CouplingsInfo(
            alphas=alpharef[0],
            alphaem=alpharef[1],
            ref=(muref, 5),
        )
        m2c = 2
        m2b = 25
        m2t = 30625
        threshold_list = [m2c / masses[0], m2b / masses[1], m2t / masses[2]]
        mathematica_val = -0.000169117
        # collect my values
        as_NNLO = Couplings(
            couplings,
            order=(3, 0),
            method=CouplingEvolutionMethod.EXPANDED,
            masses=masses,
            hqm_scheme=QuarkMassScheme.POLE,
            thresholds_ratios=threshold_list,
        )
        as_N3LO = Couplings(
            couplings,
            order=(4, 0),
            method=CouplingEvolutionMethod.EXPANDED,
            masses=masses,
            hqm_scheme=QuarkMassScheme.POLE,
            thresholds_ratios=threshold_list,
        )
        np.testing.assert_allclose(
            mathematica_val, as_N3LO.a(Q2)[0] - as_NNLO.a(Q2)[0], rtol=5e-7
        )

    def test_scale_types(self):
        """Test that different scalar/array types for scale_to are safely handled (#371)."""
        couplings = CouplingsInfo(
            alphas=0.118,
            alphaem=0.00781,
            ref=(91.0, 5),
        )
        sc = Couplings(
            couplings,
            order=(2, 0),
            method=CouplingEvolutionMethod.EXPANDED,
            masses=masses,
            hqm_scheme=QuarkMassScheme.POLE,
            thresholds_ratios=(1.0, 1.0, 1.0),
        )
        # reference evaluation with float
        ref = sc.a(100.0)

        # test np.float64, 0d array, and 1d 1-element array
        for scale in [np.float64(100.0), np.array(100.0), np.array([100.0])]:
            res = sc.a(scale)
            np.testing.assert_allclose(res, ref)

        # compute() directly with array inputs
        res_comp = sc.compute(sc.a_ref, 5, 3, np.array([91.0**2]), np.array([100.0]))
        np.testing.assert_allclose(res_comp, ref)

        # multi-element arrays should raise TypeError
        with pytest.raises(TypeError):
            sc.a(np.array([100.0, 200.0]))

    def test_expanded_alphaem_running_long_path(self):
        """Check the QCD correction to the expanded alphaem running on long paths."""
        couplings = CouplingsInfo.from_dict(
            dict(
                alphas=0.118,
                alphaem=0.00781,
                ref=(91.0, 5),
                em_running=True,
            )
        )
        sc = {
            method: Couplings(
                couplings,
                (1, 1),
                method=method,
                masses=masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[0.0, 0.0, np.inf],
            )
            for method in [
                CouplingEvolutionMethod.EXPANDED,
                CouplingEvolutionMethod.EXACT,
            ]
        }
        for q2 in [1.65**2, 1e1, 1e6, 1e8, 1e10]:
            np.testing.assert_allclose(
                sc[CouplingEvolutionMethod.EXPANDED].a_em(q2),
                sc[CouplingEvolutionMethod.EXACT].a_em(q2),
                rtol=3e-4,
            )

    def test_beta_qed_aem2as2_running(self):
        """Check that beta_QED^(2,2) enters the alphaem running from NNLO QCD on."""
        nf, nl = 5, 3
        alpharef = np.array([0.118, 0.00781])
        muref = 91.0
        couplings = CouplingsInfo.from_dict(
            dict(
                alphas=alpharef[0],
                alphaem=alpharef[1],
                ref=(muref, nf),
                em_running=True,
            )
        )
        b_qcd = [beta_qcd((k, 0), nf) for k in (2, 3, 4)]
        b_mix = beta_qcd((2, 1), nf)
        b_qed = {k: beta_qed(k, nf, nl) for k in [(0, 2), (1, 2), (2, 2)]}

        def reference(qcd, with_22, q2):
            def rge(_t, a):
                das = -(a[0] ** 2) * (
                    sum(a[0] ** k * b for k, b in enumerate(b_qcd[:qcd])) + a[1] * b_mix
                )
                dae = -(a[1] ** 2) * (
                    b_qed[(0, 2)]
                    + a[0] * b_qed[(1, 2)]
                    + with_22 * a[0] ** 2 * b_qed[(2, 2)]
                )
                return [das, dae]

            res = solve_ivp(
                rge,
                (0, np.log(q2 / muref**2)),
                alpharef / (4.0 * np.pi),
                method="Radau",
                rtol=1e-10,
                atol=1e-14,
            )
            return res.y[:, -1]

        for qcd in [2, 3]:
            sc = Couplings(
                couplings,
                (qcd, 1),
                method=CouplingEvolutionMethod.EXACT,
                masses=masses,
                hqm_scheme=QuarkMassScheme.POLE,
                thresholds_ratios=[0.0, 0.0, np.inf],
            )
            for q2 in [1e1, 1e6]:
                a_em = sc.a_em(q2)
                with_22 = reference(qcd, True, q2)[1]
                without_22 = reference(qcd, False, q2)[1]
                # the term is visible ...
                assert abs(with_22 / without_22 - 1) > 2e-5
                # ... and only included from NNLO QCD on
                expected, other = (
                    (with_22, without_22) if qcd >= 3 else (without_22, with_22)
                )
                np.testing.assert_allclose(a_em, expected, rtol=2e-6)
                assert abs(a_em / other - 1) > 1e-5
