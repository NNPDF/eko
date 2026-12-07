//! Longitudinally polarized, space-like heavy-flavor matching.
//!
//! We use $L = \ln(\mu_F^2/m_h^2)$, the opposite sign to the logarithm in
//! [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv). At two loops the
//! pure-singlet entry includes the finite M-scheme transformation. The gluonic
//! entries follow the Python reference convention (see [issue 268](https://github.com/NNPDF/eko/issues/268)).

use crate::constants::MAX_ORDER_QCD;
use crate::harmonics::cache::Cache;
use crate::operator_matrix_elements::unpolarized::spacelike::as2::A_qq_ns;
use num::{Zero, complex::Complex};

mod as1;
mod as2;

/// Allocate the fixed-size tower on the stack and check the requested order.
fn empty_tower<const D: usize>(order: usize) -> [[[Complex<f64>; D]; D]; MAX_ORDER_QCD - 2] {
    assert!(
        order <= 2,
        "polarized matching is implemented through two loops"
    );
    [[[Complex::zero(); D]; D]; MAX_ORDER_QCD - 2]
}

/// Compute the tower of the polarized, space-like singlet |OME|.
///
/// Evaluates the first `matching_order_qcd` coefficients at the Mellin moment in `cache`,
/// with `nf` light flavors below threshold and $L = \ln(\mu_F^2/m_h^2)$.
/// Returns an array of shape `(MAX_ORDER_QCD - 2, 3, 3)` in the gluon, light singlet,
/// heavy-quark basis. The first matrix is the one-loop coefficient. Unrequested entries are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$: Eqs. (104) and (186) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
/// - $a_s^2$: Eqs. (111), (133), (138), (174) and (187) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
///
/// # Panics
///
/// Panics for matching orders above two.
pub fn A_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    L: f64,
) -> [[[Complex<f64>; 3]; 3]; MAX_ORDER_QCD - 2] {
    let mut tower = empty_tower(matching_order_qcd);
    if matching_order_qcd >= 1 {
        tower[0] = as1::A_singlet(cache, nf, L);
    }
    if matching_order_qcd >= 2 {
        tower[1] = as2::A_singlet(cache, nf, L);
    }
    tower
}

/// Compute the tower of the polarized, space-like non-singlet |OME|.
///
/// Evaluates the first `matching_order_qcd` coefficients at the Mellin moment in `cache`
/// with $L = \ln(\mu_F^2/m_h^2)$. They are independent of the light-flavor count `nf`.
/// Returns an array of shape `(MAX_ORDER_QCD - 2, 2, 2)` in the light and heavy-quark
/// basis. The first matrix is the one-loop coefficient. Unrequested entries are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$: The non-singlet coefficient vanishes.
/// - $a_s^2$: Only the light-light entry contributes, Eq. (133) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
///
/// # Panics
///
/// Panics for matching orders above two.
pub fn A_non_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    L: f64,
) -> [[[Complex<f64>; 2]; 2]; MAX_ORDER_QCD - 2] {
    let mut tower = empty_tower(matching_order_qcd);
    if matching_order_qcd == 2 {
        tower[1][0][0] = A_qq_ns(cache, nf, L);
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
        let mut one_loop = [[zero; 3]; 3];
        one_loop[0][0] = cmplx!(-1., 0.);
        one_loop[2][0] = cmplx!(0.5672844480257856, 0.02256244963738919);
        let mut two_loop = [[zero; 3]; 3];
        two_loop[0][0] = cmplx!(-23.655288894279654, -1.085433258440041);
        two_loop[0][1] = cmplx!(5.535743196326397, -1.625113786958242);
        two_loop[1][1] = cmplx!(-1.185748154588731, -0.409906546615632);
        two_loop[2][0] = cmplx!(-0.8589893335796184, -11.722910525454054);
        two_loop[2][1] = cmplx!(-3.2595739300114417, 1.8687132176677461);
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
        // Eq. (175) evaluated at 80 decimal digits using the digamma and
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
        // Non-singlet axial-current conservation and vanishing one-loop heavy-gluon mixing.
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
