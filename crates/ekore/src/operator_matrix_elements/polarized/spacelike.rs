//! Longitudinally polarized, space-like heavy-flavor matching.
//!
//! We use $L = \ln(\mu_F^2/m_h^2)$, the opposite sign to the logarithm in
//! [Bierenbaum et al.](crate::bib::Bierenbaum2022biv). At two loops the
//! pure-singlet entry includes the finite M-scheme transformation. The gluonic
//! entries follow the Python reference convention (see [issue 268](https://github.com/NNPDF/eko/issues/268)).

use crate::harmonics::cache::Cache;
use num::Zero;
use num::complex::Complex;

mod as1;
mod as2;

/// Highest power of the strong coupling in the polarized matching coefficients.
pub const MAX_MATCHING_ORDER: usize = 2;

/// Singlet matching coefficients in the gluon, light singlet, heavy-quark basis.
///
/// Evaluates Eqs. (104), (111), (133), (138), (174), (186) and (187) of
/// [Bierenbaum et al.](crate::bib::Bierenbaum2022biv) at the moment in `cache`,
/// with `nf` active flavors below threshold. The first axis indexes powers of
/// the strong coupling starting at one. Unrequested coefficients are zero.
///
/// # Panics
///
/// Panics for orders above [`MAX_MATCHING_ORDER`].
pub fn A_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    L: f64,
) -> [[[Complex<f64>; 3]; 3]; MAX_MATCHING_ORDER] {
    assert!(
        matching_order_qcd <= MAX_MATCHING_ORDER,
        "polarized matching is implemented through two loops"
    );
    let mut tower = [[[Complex::zero(); 3]; 3]; MAX_MATCHING_ORDER];
    if matching_order_qcd >= 1 {
        tower[0] = as1::A_singlet(cache, nf, L);
    }
    if matching_order_qcd >= 2 {
        tower[1] = as2::A_singlet(cache, nf, L);
    }
    tower
}

/// Non-singlet matching coefficients in the light and heavy-quark basis.
///
/// The one-loop term vanishes. At two loops only the light-light entry survives,
/// given by Eq. (133) of [Bierenbaum et al.](crate::bib::Bierenbaum2022biv).
/// It is independent of the number of light flavors. Unrequested slots are zero.
///
/// # Panics
///
/// Panics for orders above [`MAX_MATCHING_ORDER`].
pub fn A_non_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    _nf: u8,
    L: f64,
) -> [[[Complex<f64>; 2]; 2]; MAX_MATCHING_ORDER] {
    assert!(
        matching_order_qcd <= MAX_MATCHING_ORDER,
        "polarized matching is implemented through two loops"
    );
    let mut tower = [[[Complex::zero(); 2]; 2]; MAX_MATCHING_ORDER];
    if matching_order_qcd == 2 {
        tower[1][0][0] = as2::A_qq_ns(cache, L);
    }
    tower
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};

    #[test]
    fn fixed_complex_moment() {
        // Python reference, including the finite pure-singlet shift at nf = 4.
        let mut cache = Cache::new(cmplx!(2., 0.75));
        let tower = A_singlet(2, &mut cache, 4, 1.5);
        let zero = Complex::zero();
        let one_loop = [
            [cmplx!(-1., 0.), zero, zero],
            [zero; 3],
            [cmplx!(0.5672844480257856, 0.02256244963738919), zero, zero],
        ];
        let two_loop = [
            [
                cmplx!(-23.655288894279654, -1.085433258440041),
                cmplx!(5.535743196326397, -1.625113786958242),
                zero,
            ],
            [zero, cmplx!(-1.185748154588731, -0.409906546615632), zero],
            [
                cmplx!(-0.8589893335796184, -11.722910525454054),
                cmplx!(-3.2595739300114417, 1.8687132176677461),
                zero,
            ],
        ];
        assert_approx_eq_cmplx_2d!(f64, tower[0], one_loop, 3, epsilon = 1e-14);
        assert_approx_eq_cmplx_2d!(f64, tower[1], two_loop, 3, epsilon = 1e-13);
        let ns = A_non_singlet(2, &mut cache, 4, 1.5);
        assert_eq!(ns[0], [[zero; 2]; 2]);
        assert_eq!(ns[1], [[tower[1][1][1], zero], [zero; 2]]);
        assert_eq!(A_singlet(1, &mut cache, 4, 1.5)[1], [[zero; 3]; 3]);
        assert_eq!(A_singlet(0, &mut cache, 4, 1.5), [[[zero; 3]; 3]; 2]);
    }

    #[test]
    fn gluon_quark_near_negative_pole() {
        // Eq. (174) evaluated at 80 decimal digits using the digamma and
        // trigamma definitions of S1 and S2. The unshifted double-precision
        // expression subtracts terms of order 1/|N+1|^3 at this point.
        let mut cache = Cache::new(cmplx!(-1., 1e-4));
        let gq = A_singlet(2, &mut cache, 4, 0.)[1][0][1];
        assert_approx_eq_cmplx!(
            f64,
            gq,
            cmplx!(-8.324839641396403, 55308.64110845179),
            rel = 1e-13
        );
    }

    #[test]
    fn first_moment() {
        // Quark-number conservation and vanishing one-loop heavy-gluon mixing.
        let mut cache = Cache::new(cmplx!(1., 0.));
        for l in [-2., 0., 2.] {
            assert_eq!(A_singlet(1, &mut cache, 3, l)[0][2][0], Complex::zero());
            let ns = A_non_singlet(2, &mut cache, 6, l);
            assert_approx_eq_cmplx!(f64, ns[1][0][0], cmplx!(0., 0.), epsilon = 1e-13);
        }
    }

    #[test]
    #[should_panic(expected = "through two loops")]
    fn singlet_rejects_three_loops() {
        A_singlet(3, &mut Cache::new(cmplx!(2., 0.)), 4, 0.);
    }

    #[test]
    #[should_panic(expected = "through two loops")]
    fn non_singlet_rejects_three_loops() {
        A_non_singlet(3, &mut Cache::new(cmplx!(2., 0.)), 4, 0.);
    }
}
