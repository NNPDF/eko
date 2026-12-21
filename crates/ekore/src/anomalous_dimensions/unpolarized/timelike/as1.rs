//! |LO| |QCD|.

use num::complex::Complex;

use crate::constants::{CA, CF};
use crate::harmonics::cache::{Cache, K};

/// Compute the |LO| quark-quark anomalous dimension.
///
/// Implements Eq. (B.3) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy].
pub(super) fn gamma_qq(c: &mut Cache, _nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    CF * (-3.0 + (4.0 * S1) - 2.0 / (N * (N + 1.0)))
}

/// Compute the |LO| quark-gluon anomalous dimension.
///
/// Implements Eq. (B.4) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// and Eq. (A1) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_qg(c: &mut Cache, _nf: u8) -> Complex<f64> {
    let N = c.n();
    -(N.powu(2) + N + 2.0) / (N * (N + 1.0) * (N + 2.0))
}

/// Compute the |LO| gluon-quark anomalous dimension.
///
/// Implements Eq. (B.5) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// and Eq. (A1) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_gq(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    -4.0 * (nf as f64) * CF * (N.powu(2) + N + 2.0) / (N * (N - 1.0) * (N + 1.0))
}

/// Compute the |LO| gluon-gluon anomalous dimension.
///
/// Implements Eq. (B.6) of [\[Mitov:2006wy\]][crate::bib::Mitov2006wy].
pub(super) fn gamma_gg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    (2.0 * (nf as f64) - 11.0 * CA) / 3.0
        + 4.0 * CA * (S1 - 1.0 / (N * (N - 1.0)) - 1.0 / ((N + 1.0) * (N + 2.0)))
}

/// Compute the |LO| non-singlet anomalous dimension.
pub(super) fn gamma_ns(c: &mut Cache, nf: u8) -> Complex<f64> {
    gamma_qq(c, nf)
}

/// Compute the |LO| singlet anomalous dimension matrix.
///
/// Implements Eq. (2.13) of [\[Gluck:1992zx\]][crate::bib::Gluck1992zx].
pub(super) fn gamma_singlet(c: &mut Cache, nf: u8) -> [[Complex<f64>; 2]; 2] {
    [
        [gamma_qq(c, nf), gamma_gq(c, nf)],
        [gamma_qg(c, nf), gamma_gg(c, nf)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anomalous_dimensions::unpolarized::spacelike as sl;
    use crate::harmonics::cache::Cache;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};
    use num::complex::Complex;

    const NF: u8 = 5;

    /// Implements 1905.01310 Eq. (A6).
    fn n3(nf: u8) -> [[Complex<f64>; 2]; 2] {
        let nf = nf as f64;
        let gTqq0 = 25.0 / 6.0 * CF;
        let gTgq0 = -7.0 / 6.0 * CF;
        let gTqg0 = -7.0 / 15.0 * nf;
        let gTgg0 = 14.0 / 5.0 * CA + 2.0 / 3.0 * nf;

        [
            [cmplx!(gTqq0, 0.), cmplx!(gTgq0 * 2.0 * nf, 0.)],
            [cmplx!(gTqg0 / (2.0 * nf), 0.), cmplx!(gTgg0, 0.)],
        ]
    }

    #[test]
    fn qq() {
        let mut c = Cache::new(cmplx!(1., 0.));
        assert_approx_eq_cmplx!(f64, gamma_qq(&mut c, NF), cmplx!(0., 0.), epsilon = 1e-12);
        assert_approx_eq_cmplx!(
            f64,
            gamma_qq(&mut c, NF),
            sl::as1::gamma_ns(&mut c, NF),
            epsilon = 1e-12
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_ns(&mut c, NF),
            gamma_qq(&mut c, NF),
            epsilon = 1e-12
        );
    }

    #[test]
    fn qg() {
        let mut c = Cache::new(cmplx!(2., 0.));
        assert_approx_eq_cmplx!(
            f64,
            gamma_qg(&mut c, NF),
            cmplx!(-1.0 / 3.0, 0.),
            epsilon = 1e-12
        );
    }

    #[test]
    fn gq() {
        let mut c = Cache::new(cmplx!(3., 0.));
        assert_approx_eq_cmplx!(
            f64,
            gamma_gq(&mut c, NF),
            cmplx!(-140.0 / 9.0, 0.),
            epsilon = 1e-12
        );
    }

    #[test]
    fn gg() {
        let mut c = Cache::new(cmplx!(2., 0.));
        assert_approx_eq_cmplx!(
            f64,
            gamma_gg(&mut c, NF),
            cmplx!(10.0 / 3.0, 0.),
            epsilon = 1e-12
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_gg(&mut c, NF),
            sl::gamma_singlet_qcd(1, &mut c, NF, [0; 4])[0][1][1],
            epsilon = 1e-12
        );
    }

    #[test]
    fn singlet_n3() {
        // test against 1905.01310
        let mut c = Cache::new(cmplx!(3., 0.));
        for nf in 3..=6 {
            assert_approx_eq_cmplx_2d!(f64, gamma_singlet(&mut c, nf), n3(nf), 2, rel = 1e-12);
        }
    }
}
