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
