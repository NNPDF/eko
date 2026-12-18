//! The unpolarized, time-like |OME|.

use crate::constants::MAX_ORDER_QCD;
use crate::harmonics::cache::Cache;
use num::Zero;
use num::complex::Complex;

mod as1;

/// Compute the tower of the unpolarized, time-like singlet |OME|.
///
/// This function computes the first `matching_order_qcd` entries at the Mellin variable set in `cache`
/// using `nf` light flavors and `L`, logarithm of the squared ratio of factorization scale and mass
/// $\ln(\mu_F^2 / m_h^2)$.
///
/// Returns an array of shape `(MAX_ORDER_QCD - 3, 3, 3)`. Only the first `matching_order_qcd`
/// entries along the outer axis are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Cacciari:2005ry\]][crate::bib::Cacciari2005ry]
///
/// # Panics
///
/// Panics if `matching_order_qcd` is larger than the currently available order.
pub fn A_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    L: f64,
) -> [[[Complex<f64>; 3]; 3]; MAX_ORDER_QCD - 3] {
    if matching_order_qcd >= 2 {
        panic!("Time-like OME beyond NLO is not yet implemented");
    }
    let mut A_s = [[[Complex::<f64>::zero(); 3]; 3]; MAX_ORDER_QCD - 3];
    if matching_order_qcd >= 1 {
        A_s[0] = as1::A_singlet(cache, nf, L);
    }
    A_s
}

/// Compute the tower of the unpolarized, time-like non-singlet |OME|.
///
/// This function computes the first `matching_order_qcd` entries at the Mellin variable set in `cache`
/// using `nf` light flavors and `L`, logarithm of the squared ratio of factorization scale and mass
/// $\ln(\mu_F^2 / m_h^2)$.
///
/// Returns an array of shape `(MAX_ORDER_QCD - 3, 2, 2)`. Only the first `matching_order_qcd`
/// entries along the outer axis are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Cacciari:2005ry\]][crate::bib::Cacciari2005ry]
///
/// # Panics
///
/// Panics if `matching_order_qcd` is larger than the currently available order.
pub fn A_non_singlet(
    matching_order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    L: f64,
) -> [[[Complex<f64>; 2]; 2]; MAX_ORDER_QCD - 3] {
    if matching_order_qcd >= 2 {
        panic!("Time-like OME beyond NLO is not yet implemented");
    }
    let mut A_ns = [[[Complex::<f64>::zero(); 2]; 2]; MAX_ORDER_QCD - 3];
    if matching_order_qcd >= 1 {
        A_ns[0] = as1::A_ns(cache, nf, L);
    }
    A_ns
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};
    use num::complex::Complex;

    #[test]
    fn test_shapes() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(0., 1.);
        const L: f64 = 0.0;
        for matching_order_qcd in 0..=1usize {
            let mut cache = Cache::new(N);
            let a_s = A_singlet(matching_order_qcd, &mut cache, NF, L);
            assert_eq!(a_s.len(), MAX_ORDER_QCD - 3);
            assert_eq!(a_s[0].len(), 3);
            assert_eq!(a_s[0][0].len(), 3);
            // slots beyond matching_order_qcd must be zero
            for item in a_s.iter().skip(matching_order_qcd) {
                assert_approx_eq_cmplx_2d!(f64, item, [[cmplx!(0., 0.); 3]; 3], 3);
            }
            let a_ns = A_non_singlet(matching_order_qcd, &mut cache, NF, L);
            assert_eq!(a_ns.len(), MAX_ORDER_QCD - 3);
            assert_eq!(a_ns[0].len(), 2);
            assert_eq!(a_ns[0][0].len(), 2);
            // slots beyond matching_order_qcd must be zero
            for item in a_ns.iter().skip(matching_order_qcd) {
                assert_approx_eq_cmplx_2d!(f64, item, [[cmplx!(0., 0.); 2]; 2], 2);
            }
        }
    }

    #[test]
    fn test_a_non_singlet() {
        const NF: u8 = 5;
        const N: Complex<f64> = cmplx!(1., 1.);
        const L: f64 = 1.0;
        let mut cache = Cache::new(N);
        let a_ns = A_non_singlet(1, &mut cache, NF, L);
        assert_approx_eq_cmplx_2d!(f64, a_ns[0], [[cmplx!(0., 0.); 2]; 2], 2, epsilon = 1e-14);
    }

    #[test]
    fn test_a_singlet() {
        const NF: u8 = 5;
        const N: Complex<f64> = cmplx!(1., 1.);
        const L: f64 = 1.0;
        let mut cache = Cache::new(N);
        let a_s = A_singlet(1, &mut cache, NF, L);
        let expected = [
            [cmplx!(-2.0 / 3.0, 0.), cmplx!(0., 0.), cmplx!(0., 0.)],
            [cmplx!(0., 0.), cmplx!(0., 0.), cmplx!(0., 0.)],
            [
                cmplx!(-752.0 / 75.0, 112.0 / 25.0),
                cmplx!(0., 0.),
                cmplx!(0., 0.),
            ],
        ];
        assert_approx_eq_cmplx_2d!(f64, a_s[0], expected, 3, epsilon = 1e-12);
    }

    #[test]
    #[should_panic(expected = "Time-like OME beyond NLO is not yet implemented")]
    fn test_a_singlet_order2_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        const L: f64 = 0.0;
        let mut cache = Cache::new(N);
        A_singlet(2, &mut cache, NF, L);
    }

    #[test]
    #[should_panic(expected = "Time-like OME beyond NLO is not yet implemented")]
    fn test_a_non_singlet_order2_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        const L: f64 = 0.0;
        let mut cache = Cache::new(N);
        A_non_singlet(2, &mut cache, NF, L);
    }
}
