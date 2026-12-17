//! |NNLO| |QCD|.

use num::complex::Complex;

use super::super::super::unpolarized::spacelike::as3::gamma_nsm as unpol_nsm;
use super::super::super::unpolarized::spacelike::as3::gamma_nsp as unpol_nsp;
use crate::constants::ZETA2;
use crate::harmonics::cache::{Cache, K};

/// Compute the singlet-like non-singlet anomalous dimension.
///
/// Implements Eq. (3.8) of [\[Moch:2004pa\]][crate::bib::Moch2004pa].
pub(super) fn gamma_nsp(c: &mut Cache, nf: u8) -> Complex<f64> {
    unpol_nsm(c, nf)
}

/// Compute the valence-like non-singlet anomalous dimension.
///
/// Implements Eq. (3.7) of [\[Moch:2004pa\]][crate::bib::Moch2004pa].
pub(super) fn gamma_nsm(c: &mut Cache, nf: u8) -> Complex<f64> {
    unpol_nsp(c, nf)
}

/// Compute the parametrized |NNLO| gluon-gluon polarized anomalous dimension.
///
/// Implements Eq. (4.12) of [\[Moch:2014sna\]][crate::bib::Moch2014sna].
pub(super) fn gamma_gg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let E1 = S1 / N.powu(2) + (-ZETA2 + S2) / N;
    let nf = nf as f64;

    #[rustfmt::skip]
    let gg_nf0 =
        4427.76
        - 12292.0 * E1
        + 12096.0 / N.powu(5)
        - 22665.0 / N.powu(4)
        + 21804.0 / N.powu(3)
        - 23091.0 / N.powu(2)
        + 33631.5 / N
        - 7002.0 / (1.0 + N).powu(4)
        - 1726.0 / (1.0 + N).powu(3)
        - 13247.0 / (1.0 + N).powu(2)
        - 39925.0 / (1.0 + N)
        + 13447.0 / (2.0 + N)
        - 4576.0 / (3.0 + N)
        - 2643.52 * S1
        + (9446.0 * S1) / N
        - (13247.0 * S1) / (1.0 + N);

    #[rustfmt::skip]
    let gg_nf1 =
        -528.536
        - 7932.0 * E1
        - 6128.0 / (9.0 * N.powu(5))
        + 2146.79 / N.powu(4)
        - 3754.4 / N.powu(3)
        + 3524.0 / N.powu(2)
        - 1585.67 / N
        - 786.0 / (1.0 + N).powu(4)
        + 1226.2 / (1.0 + N).powu(3)
        - 6746.0 / (1.0 + N).powu(2)
        + 2648.6 / (1.0 + N)
        - 2160.8 / (2.0 + N)
        + 1251.7 / (3.0 + N)
        + 412.172 * S1
        + (7041.7 * S1) / N
        - (6746.0 * S1) / (1.0 + N);

    #[rustfmt::skip]
    let gg_nf2 =
        6.4607
        - 16.944 * E1
        + 7.0854 / N.powu(4)
        - 13.358 / N.powu(3)
        + 13.29 / N.powu(2)
        - 18.3838 / N
        + 31.528 / (1.0 + N).powu(3)
        + 32.905 / (1.0 + N)
        - 18.3 / (2.0 + N)
        + 2.637 / (3.0 + N)
        + (16.0 * S1) / 9.0
        + (0.21 * S1) / N;

    -(gg_nf0 + gg_nf1 * nf + gg_nf2 * nf.powi(2))
}

/// Compute the parametrized |NNLO| quark-gluon polarized anomalous dimension.
///
/// Implements Eq. (4.10) of [\[Moch:2014sna\]][crate::bib::Moch2014sna].
pub(super) fn gamma_qg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S3 = c.get(K::S3);
    let S4 = c.get(K::S4);
    let B3 = (-S1.powu(3) - 3.0 * S1 * S2 - 2.0 * S3) / N;
    let B4 = (S1.powu(4) + 6.0 * S1.powu(2) * S2 + 3.0 * S2.powu(2) + 8.0 * S1 * S3 + 6.0 * S4) / N;
    let E1 = S1 / N.powu(2) + (-ZETA2 + S2) / N;
    let nf = nf as f64;

    #[rustfmt::skip]
    let qg_nf1 =
        -5.3 * B3
        + 3.784 * B4
        + 825.4 * E1
        - 1208.0 / N.powu(5)
        + 2313.84 / N.powu(4)
        - 1789.6 / N.powu(3)
        + 1461.2 / N.powu(2)
        - 2972.4 / N
        + 439.8 / (1.0 + N).powu(4)
        + 2290.6 / (1.0 + N).powu(3)
        + 4672.0 / (1.0 + N)
        - 1221.6 / (2.0 + N)
        - 18.0 / (3.0 + N)
        - (278.32 * S1) / N
        - (90.26 * S1.powu(2)) / N
        - (90.26 * S2) / N;

    #[rustfmt::skip]
    let qg_nf2 =
        0.7374 * B3
        - 47.3 * E1
        + 128.0 / (3.0 * N.powu(5))
        - 184.434 / N.powu(4)
        + 393.92 / N.powu(3)
        - 526.3 / N.powu(2)
        + 499.65 / N
        - 61.116 / (1.0 + N).powu(4)
        + 358.2 / (1.0 + N).powu(3)
        - 432.18 / (1.0 + N)
        - 141.63 / (2.0 + N)
        - 11.34 / (3.0 + N)
        + (6.256 * S1) / N
        + (7.32 * S1.powu(2)) / N
        + (7.32 * S2) / N;

    -(qg_nf1 * nf + qg_nf2 * nf.powi(2))
}

/// Compute the parametrized |NNLO| gluon-quark polarized anomalous dimension.
///
/// Implements Eq. (4.11) of [\[Moch:2014sna\]][crate::bib::Moch2014sna].
pub(super) fn gamma_gq(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S3 = c.get(K::S3);
    let S4 = c.get(K::S4);
    let B3 = (-S1.powu(3) - 3.0 * S1 * S2 - 2.0 * S3) / N;
    let B4 = (S1.powu(4) + 6.0 * S1.powu(2) * S2 + 3.0 * S2.powu(2) + 8.0 * S1 * S3 + 6.0 * S4) / N;
    let E1 = S1 / N.powu(2) + (-ZETA2 + S2) / N;
    let nf = nf as f64;

    #[rustfmt::skip]
    let gq_nf0 =
        59.3 * B3
        + 5.143 * B4
        - 1424.8 * E1
        + 92096.0 / (27.0 * N.powu(5))
        - 5328.02 / N.powu(4)
        + 4280.0 / N.powu(3)
        - 4046.6 / N.powu(2)
        + 6159.0 / N
        - 1050.6 / (1.0 + N).powu(4)
        - 1701.4 / (1.0 + N).powu(3)
        - 3825.9 / (1.0 + N)
        + 1942.0 / (2.0 + N)
        - 742.1 / (3.0 + N)
        - (1843.7 * S1) / N
        + (451.55 * S1.powu(2)) / N
        + (451.55 * S2) / N;

    #[rustfmt::skip]
    let gq_nf1 =
        -4.963 * B3
        - 16.18 * E1
        - 1024.0 / (9.0 * N.powu(5))
        + 236.323 / N.powu(4)
        - 404.92 / N.powu(3)
        + 308.98 / N.powu(2)
        - 301.07 / N
        + 180.138 / (1.0 + N).powu(4)
        - 253.06 / (1.0 + N).powu(3)
        - 296.0 / (1.0 + N)
        + 406.13 / (2.0 + N)
        - 101.62 / (3.0 + N)
        + (171.78 * S1) / N
        - (47.86 * S1.powu(2)) / N
        - (47.86 * S2) / N;

    #[rustfmt::skip]
    let gq_nf2 =
        -(64.0 / (9.0 * N))
        - 32.0 / (9.0 * (1.0 + N).powu(3))
        - 32.0 / (27.0 * (1.0 + N).powu(2))
        + 160.0 / (27.0 * (1.0 + N))
        - (128.0 * S1) / (27.0 * N)
        - (32.0 * S1) / (9.0 * (1.0 + N).powu(2))
        - (32.0 * S1) / (27.0 * (1.0 + N))
        + (32.0 * S1.powu(2)) / (9.0 * N)
        - (16.0 * S1.powu(2)) / (9.0 * (1.0 + N))
        + (32.0 * S2) / (9.0 * N)
        - (16.0 * S2) / (9.0 * (1.0 + N));

    -(gq_nf0 + gq_nf1 * nf + gq_nf2 * nf.powi(2))
}

/// Compute the parametrized |NNLO| pure-singlet quark-quark polarized anomalous dimension.
///
/// Implements Eq. (4.9) of [\[Moch:2014sna\]][crate::bib::Moch2014sna].
pub(super) fn gamma_ps(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S2 = c.get(K::S2);
    let S3 = c.get(K::S3);
    let B3 = (-S1.powu(3) - 3.0 * S1 * S2 - 2.0 * S3) / N;
    let B31 = (-(1.0 / (1.0 + N) + S1).powu(3)
        - 3.0 * (1.0 / (1.0 + N) + S1) * (1.0 / (1.0 + N).powu(2) + S2)
        - 2.0 * (1.0 / (1.0 + N).powu(3) + S3))
        / (1.0 + N);
    let E1 = S1 / N.powu(2) + (-ZETA2 + S2) / N;
    let E11 = (1.0 / (1.0 + N) + S1) / (1.0 + N).powu(2)
        + (1.0 / (1.0 + N).powu(2) - ZETA2 + S2) / (1.0 + N);
    let nf = nf as f64;

    #[rustfmt::skip]
    let ps_nf1 =
        (1.0 / 9.0)
        * (
            -58.869 * B3
            + 58.869 * B31
            + 2093.13 * E1
            - 2093.13 * E11
            - 2752.0 / N.powu(5)
            + 4909.67 / N.powu(4)
            - 6634.8 / N.powu(3)
            + 6651.0 / N.powu(2)
            - 12263.4 / N
            + 2752.0 / (1.0 + N).powu(5)
            - 508.669 / (1.0 + N).powu(4)
            + 13160.0 / (1.0 + N).powu(3)
            - 8493.84 / (1.0 + N).powu(2)
            + 26820.0 / (1.0 + N)
            - 4401.0 / (2.0 + N).powu(4)
            - 6298.2 / (2.0 + N).powu(3)
            - 20629.8 / (2.0 + N)
            + 7579.89 / (3.0 + N)
            - 1506.69 / (4.0 + N)
            + (1842.84 * S1) / N
            + (226.98 * S1) / (1.0 + N).powu(2)
            - (1842.84 * S1) / (1.0 + N)
            - (113.49 * S1.powu(2)) / N
            + (113.49 * S1.powu(2)) / (1.0 + N)
            - (113.49 * S2) / N
            + (113.49 * S2) / (1.0 + N)
        );

    #[rustfmt::skip]
    let ps_nf2 =
        (1.0 / 9.0)
        * (
            -(63.4014 / N.powu(4))
            + 239.166 / N.powu(3)
            - 409.338 / N.powu(2)
            + 442.17 / N
            + 107.968 / (1.0 + N).powu(4)
            - 79.389 / (1.0 + N).powu(3)
            + 494.991 / (1.0 + N).powu(2)
            - 719.1 / (1.0 + N)
            - 44.5662 / (2.0 + N).powu(4)
            - 191.826 / (2.0 + N).powu(3)
            + 238.167 / (2.0 + N)
            + 34.1784 / (3.0 + N)
            + 4.5846 / (4.0 + N)
            - (85.653 * S1) / N
            - (32.049 * S1) / (1.0 + N).powu(2)
            + (85.653 * S1) / (1.0 + N)
            + (16.0245 * S1.powu(2)) / N
            - (16.0245 * S1.powu(2)) / (1.0 + N)
            + (16.0245 * S2) / N
            - (16.0245 * S2) / (1.0 + N)
        );

    -(ps_nf1 * nf + ps_nf2 * nf.powi(2))
}

/// Compute the |NNLO| sea-like polarized non-singlet anomalous dimension.
///
/// Implements Eq. (24) of [\[Moch:2015usa\]][crate::bib::Moch2015usa].
pub(super) fn gamma_nss(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    let S3 = c.get(K::S3);
    let Sm2 = c.get(K::Sm2e);
    let Sm3 = c.get(K::Sm3e);
    let Sm21 = c.get(K::Sm21e);

    #[rustfmt::skip]
    let nss_nf1 =
        (40.0 / 9.0)
        * (
            1.0 / N.powu(2)
            + (
                -(2.0 / N.powu(2))
                - 12.0 / (N.powu(4) * (1.0 + N).powu(4))
                - 42.0 / (N.powu(3) * (1.0 + N).powu(3))
                - 14.0 / (N.powu(2) * (1.0 + N).powu(2))
                + 8.0 / (N * (1.0 + N))
            )
            * S1
            + (4.0 / (N.powu(2) * (1.0 + N).powu(2)) + 6.0 / (N * (1.0 + N))) * S3
            + (
                -(4.0 / N.powu(2))
                + 8.0 / (N.powu(3) * (1.0 + N).powu(3))
                + 20.0 / (N.powu(2) * (1.0 + N).powu(2))
                + 8.0 / (N * (1.0 + N))
            )
            * Sm2
            + (32.0 * Sm21) / (N * (1.0 + N))
            + (8.0 / (N.powu(2) * (1.0 + N).powu(2)) - 20.0 / (N * (1.0 + N))) * Sm3
            + (-(16.0 / (N.powu(2) * (1.0 + N).powu(2))) + 8.0 / (N * (1.0 + N)))
            * (S1 * Sm2 - Sm21 + Sm3)
        );

    -(nss_nf1 * (nf as f64))
}

/// Compute the |NNLO| valence polarized non-singlet anomalous dimension.
///
/// Implements Eq. (23) of [\[Moch:2015usa\]][crate::bib::Moch2015usa].
pub(super) fn gamma_nsv(c: &mut Cache, nf: u8) -> Complex<f64> {
    gamma_nsm(c, nf) + gamma_nss(c, nf)
}

/// Compute the |NNLO| polarized singlet anomalous dimension matrix.
pub(super) fn gamma_singlet(c: &mut Cache, nf: u8) -> [[Complex<f64>; 2]; 2] {
    let gamma_qq = gamma_nsp(c, nf) + gamma_ps(c, nf);
    [
        [gamma_qq, gamma_qg(c, nf)],
        [gamma_gq(c, nf), gamma_gg(c, nf)],
    ]
}

#[cfg(test)]
mod tests {
    use super::super::as2::gamma_gq as as2_gamma_gq;
    use super::*;
    use crate::constants::{ZETA2, ZETA3};
    use crate::harmonics::cache::Cache;
    use crate::{assert_approx_eq_cmplx, cmplx};
    use num::complex::Complex;

    const NF: u8 = 5;

    #[test]
    fn physical_constraints() {
        // qg helicity conservation
        let mut c = Cache::new(cmplx!(1., 0.));
        assert_approx_eq_cmplx!(
            f64,
            gamma_qg(&mut c, NF),
            cmplx!(0.00294317, 0.),
            epsilon = 1e-7
        );

        // gluon momentum
        let mut c = Cache::new(cmplx!(2., 0.));
        let gS2 = gamma_singlet(&mut c, NF);
        assert_approx_eq_cmplx!(f64, gS2[0][1] + gS2[1][1], cmplx!(9.26335, 0.), rel = 7e-4);
    }

    #[test]
    fn N2() {
        let mut c = Cache::new(cmplx!(2., 0.));
        let gS2 = gamma_singlet(&mut c, NF);
        assert_approx_eq_cmplx!(f64, gS2[0][0], gamma_nsp(&mut c, NF) + gamma_ps(&mut c, NF));
        assert_approx_eq_cmplx!(f64, gS2[0][1], gamma_qg(&mut c, NF));
        assert_approx_eq_cmplx!(f64, gS2[1][0], cmplx!(94.03246210458832, 0.), rel = 1e-12);
        assert_approx_eq_cmplx!(f64, gS2[1][1], gamma_gg(&mut c, NF));
    }

    #[test]
    fn ns_sea() {
        let ref_moments = [
            // reference value from eq 27 of Moch:2015usa
            (20. / 9.) * (23. - 12. * ZETA2 - 16. * ZETA3),
            -0.0004286694101508916 * (-12139.872394862155 - 21888. * -0.6738675265146354),
            0.5486968449931413 * (3.844116190831125 + 6.624 * -0.712742410330442),
            1.1187158441230356 + 1.927437641723356 * -0.7278824381560618,
            0.6893728427287487 + 1.1939643347050755 * -0.7354233751216146,
        ];
        for (i, &mom) in ref_moments.iter().enumerate() {
            let n = cmplx!(1. + 2. * (i as f64), 0.);
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(
                f64,
                -gamma_nss(&mut c, NF),
                cmplx!(mom * (NF as f64), 0.),
                rel = 5e-7
            );
        }
    }

    #[test]
    fn ns() {
        const N: Complex<f64> = cmplx!(3.45, 0.);
        let mut c = Cache::new(N);
        assert_approx_eq_cmplx!(
            f64,
            gamma_nsv(&mut c, NF),
            gamma_nsm(&mut c, NF) + gamma_nss(&mut c, NF)
        );
        assert_approx_eq_cmplx!(f64, unpol_nsm(&mut c, NF), gamma_nsp(&mut c, NF));
        assert_approx_eq_cmplx!(f64, unpol_nsp(&mut c, NF), gamma_nsm(&mut c, NF));
    }

    #[test]
    fn axial_anomaly() {
        // violation of the axial current conservation happens only through loops
        const N: Complex<f64> = cmplx!(1., 0.);
        let mut c = Cache::new(N);
        assert_approx_eq_cmplx!(
            f64,
            gamma_ps(&mut c, NF),
            -2.0 * (NF as f64) * as2_gamma_gq(&mut c, NF),
            rel = 3e-6
        );
        // TODO: activate this test once the beta function will be available
        // assert_approx_eq_cmplx!(
        //     f64,
        //     gamma_gg(&mut c, NF),
        //     -1.0 * beta_qcd_as4(NF),
        //     rel = 2e-5
        // );
    }
}
