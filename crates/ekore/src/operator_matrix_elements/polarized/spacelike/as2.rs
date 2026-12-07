//! |NNLO| |QCD|.

use num::{Zero, complex::Complex};
use std::f64::consts::PI;

use crate::anomalous_dimensions::polarized::spacelike::{as1, as2};
use crate::constants::{CA, CF, TR, ZETA2, ZETA3};
use crate::harmonics::cache::{Cache, K};
use crate::operator_matrix_elements::unpolarized::spacelike::as2::A_qq_ns;

/// Change in the one-loop beta function when activating one flavor.
const BETA_0_HAT: f64 = -4. / 3. * TR;

/// Flavor-independent combination of twice the LO gluon anomalous dimension
/// and twice the LO beta function in Eqs. (111) and (187).
fn pgg0_beta0(n: Complex<f64>, S1: Complex<f64>) -> Complex<f64> {
    8. * CA * (S1 - 2. / (n + n * n))
}

/// |NNLO| heavy-light pure-singlet |OME|.
///
/// Implements Eq. (138) with the M-scheme shift of Eq. (141) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
/// The constant term uses the sign yielding the first moment in Eq. (155).
fn A_hq_ps(c: &mut Cache, nf: u8, L: f64) -> Complex<f64> {
    let n = c.n();
    let p = n + 1.;
    let d2 = n.powu(2) * p.powu(2);
    let S2 = c.get(K::S2);
    let ahq = -4.
        * TR
        * CF
        * ((n + 2.) / d2)
        * ((n - 1.) * (2. * S2 + ZETA2) + (4. * n.powu(3) - 4. * n.powu(2) - 3. * n - 1.) / d2);
    let zqq =
        -CF * TR * f64::from(nf) * (8. * (2. + n) * (n.powu(2) - n - 1.)) / (n.powu(3) * p.powu(3));
    let l2 = -0.5 * as1::gamma_qg(c, 1) * as1::gamma_gq(c, 1);
    let l0 = ahq + zqq - ZETA2 * l2;
    l2 * L.powi(2) - as2::gamma_ps(c, 1) * L + l0
}

/// |NNLO| heavy-gluon |OME|.
///
/// Implements Eq. (111) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
fn A_hg(c: &mut Cache, L: f64) -> Complex<f64> {
    let n = c.n();
    let n2 = n.powu(2);
    let n3 = n.powu(3);
    let n4 = n.powu(4);
    let p = n + 1.;
    let p2 = p.powu(2);
    let p3 = p.powu(3);
    let q = n + 2.;
    let pi2 = PI.powi(2);
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S3 = c.get(K::S3);
    // The polarized singlet continues from odd moments.
    let Sm21 = c.get(K::Sm21o);
    // S_w(N/2) - S_w((N-1)/2) = 2^(w-1) (S_-w^even - S_-w^odd).
    let half_diff2 = 2. * (c.get(K::Sm2e) - c.get(K::Sm2o));
    let half_diff3 = 4. * (c.get(K::Sm3e) - c.get(K::Sm3o));

    let cf_term = 6.
        * (4. + 8. * n + 3. * n2 - 2. * n3 - 25. * n4
            + 60. * n.powu(6)
            + 52. * n.powu(7)
            + 12. * n.powu(8))
        + (n - 1.) * n2 * p2 * q * (2. + 3. * n + 3. * n2) * pi2
        + 12. * n2 * p3 * (-36. - 22. * n - 2. * n2 + n3) * S1
        + 12. * n2 * p3 * (-2. + 3. * n + 3. * n2) * S1.powu(2)
        + 12. * n2 * p2 * (2. + 33. * n + 43. * n2 + 17. * n3 + n4) * S2
        - 4. * (n - 1.) * n3 * p3 * q * (S1.powu(3) + S1 * (pi2 + 3. * S2) - 4. * S3);
    let ca_term = -24.
        * (4.
            + 12. * n
            + 33. * n2
            + 4. * n3
            + 29. * n4
            + 36. * n.powu(5)
            + 22. * n.powu(6)
            + 10. * n.powu(7)
            + 2. * n.powu(8))
        + 8. * (n - 1.) * n2 * p2 * q.powu(2) * pi2
        + 24. * n3 * p * (2. - 10. * n - n2 + 4. * n3 + n4) * S1
        + 24. * n3 * p2 * (5. + 4. * n + n2) * S1.powu(2)
        + 24. * n2 * p2 * (-16. + 15. * n + 24. * n2 + 7. * n3) * S2
        - 24. * (1. - n) * n3 * q * p2 * half_diff2
        + (1. - n)
            * n3
            * q
            * p3
            * (8. * S1.powu(3) + 72. * S1 * S2 - 24. * S1 * half_diff2 + 64. * S3
                - 6. * half_diff3
                - 36. * ZETA3
                - 96. * Sm21);
    let ahg = TR * (-2. * CF * cf_term + CA * ca_term) / (6. * n4 * p.powu(4) * q);
    let gamma_qg = as1::gamma_qg(c, 1);
    let delta = pgg0_beta0(n, S1) - 2. * as1::gamma_ns(c, 1);
    let l0 = ahg + 0.25 * gamma_qg * delta;
    let l1 = 2. * as2::gamma_qg(c, 1);
    let l2 = 0.25 * gamma_qg * (-delta - 4. * BETA_0_HAT);
    l2 * L.powi(2) - l1 * L + l0
}

/// |NNLO| gluon-quark |OME|.
///
/// Implements Eq. (175) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
fn A_gq(c: &mut Cache, L: f64) -> Complex<f64> {
    let n = c.n();
    let p = n + 1.;
    // Shift the sums to N+1 in Eq. (175). The apparent cubic and quadratic
    // poles cancel algebraically, leaving only the simple pole at N = -1.
    let S1p1 = c.get(K::S1p1);
    let S2p1 = c.get(K::S2p1);
    let prefactor = CF * TR * (n + 2.) / (n * p);
    let l0 = prefactor * (224. / 27. - (40. / 9.) * S1p1 + (4. / 3.) * (S1p1.powu(2) + S2p1));
    let l1 = 16. * prefactor * (5. / 9. - S1p1 / 3.);
    let l2 = BETA_0_HAT * as1::gamma_gq(c, 1);
    l2 * L.powi(2) - l1 * L + l0
}

/// |NNLO| gluon-gluon |OME|.
///
/// Implements Eq. (188) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
fn A_gg(c: &mut Cache, L: f64) -> Complex<f64> {
    let n = c.n();
    let p = n + 1.;
    let S1 = c.get(K::S1);
    let ggg_ca = 4.
        * (-5. * S1 / 9.
            + (-3. + 13. * n + 16. * n.powu(2) + 6. * n.powu(3) + 3. * n.powu(4))
                / (9. * n.powu(2) * p.powu(2)));
    let ggg_cf =
        (4. + 2. * n - 8. * n.powu(2) + n.powu(3) + 5. * n.powu(4) + 3. * n.powu(5) + n.powu(6))
            / (n.powu(3) * p.powu(3));
    let agg_cf = (-15. * n.powu(8)
        - 60. * n.powu(7)
        - 82. * n.powu(6)
        - 44. * n.powu(5)
        - 15. * n.powu(4)
        - 4. * n.powu(2)
        - 12. * n
        - 8.)
        / (n.powu(4) * p.powu(4));
    let agg_ca = 2.
        * (15. * n.powu(6)
            + 45. * n.powu(5)
            + 374. * n.powu(4)
            + 601. * n.powu(3)
            + 161. * n.powu(2)
            - 24. * n
            + 36.)
        / (27. * n.powu(3) * p.powu(3))
        - 4. * S1 * (47. + 56. * n) / (27. * p);
    let l0 = TR * (CF * agg_cf + CA * agg_ca);
    let l1 = 4. * TR * (CA * ggg_ca + CF * ggg_cf);
    let l2 = (2. * BETA_0_HAT * pgg0_beta0(n, S1)
        + 4. * as1::gamma_gq(c, 1) * as1::gamma_qg(c, 1)
        + 8. * BETA_0_HAT.powi(2))
        / 8.;
    l2 * L.powi(2) - l1 * L + l0
}

/// Two-loop singlet matrix in the gluon, light singlet, heavy-quark basis.
pub(super) fn A_singlet(c: &mut Cache, nf: u8, L: f64) -> [[Complex<f64>; 3]; 3] {
    let zero = Complex::zero();
    [
        [A_gg(c, L), A_gq(c, L), zero],
        [zero, A_qq_ns(c, nf, L), zero],
        [A_hg(c, L), A_hq_ps(c, nf, L), zero],
    ]
}
