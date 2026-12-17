//! The unpolarized, time-like anomalous dimensions.

use crate::constants::{MAX_ORDER_QCD, PID_NSM, PID_NSP, PID_NSV};
use crate::harmonics::cache::Cache;
use num::Zero;
use num::complex::Complex;

mod as1;
mod as2;
mod as3;

/// Compute the tower of the unpolarized, time-like non-singlet anomalous dimensions.
///
/// This function computes the first `order_qcd` entries for the |PID| `mode` at the Mellin variable
/// set in `cache` using `nf` light flavors.
///
/// Returns an array of shape `(MAX_ORDER_QCD - 1,)`. Only the first `order_qcd` entries
/// are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$
/// - $a_s^2$
/// - $a_s^3$
///
/// # Panics
///
/// Panics if `order_qcd` is larger than the currently available order or `mode` is not a valid |PID|.
pub fn gamma_ns_qcd(
    order_qcd: usize,
    mode: u16,
    cache: &mut Cache,
    nf: u8,
) -> [Complex<f64>; MAX_ORDER_QCD - 1] {
    if order_qcd >= 4 {
        panic!("Time-like beyond NNLO is not yet implemented");
    }
    let mut gamma_ns = [Complex::<f64>::zero(); MAX_ORDER_QCD - 1];
    gamma_ns[0] = as1::gamma_ns(cache, nf);
    // NLO and beyond
    if order_qcd >= 2 {
        let gamma_ns_1 = match mode {
            PID_NSP => as2::gamma_nsp(cache, nf),
            // To fill the full valence vector in NNLO we need to add gamma_ns^1 explicitly here
            PID_NSM | PID_NSV => as2::gamma_nsm(cache, nf),
            _ => panic!("Unknown non-singlet sector element"),
        };
        gamma_ns[1] = gamma_ns_1;
    }
    // NNLO and beyond
    if order_qcd >= 3 {
        let gamma_ns_2 = match mode {
            PID_NSP => as3::gamma_nsp(cache, nf),
            PID_NSM => as3::gamma_nsm(cache, nf),
            PID_NSV => as3::gamma_nsv(cache, nf),
            _ => panic!("Unknown non-singlet sector element"),
        };
        gamma_ns[2] = gamma_ns_2;
    }
    gamma_ns
}

/// Compute the tower of the unpolarized, time-like singlet anomalous dimension matrices.
///
/// This function computes the first `order_qcd` entries at the Mellin variable set in `cache` using `nf`
/// light flavors.
///
/// Returns an array of shape `(MAX_ORDER_QCD - 1, 2, 2)`. Only the first `order_qcd`
/// entries along the outer axis are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$
/// - $a_s^2$
/// - $a_s^3$
///
/// # Panics
///
/// Panics if `order_qcd` is larger than the currently available order.
pub fn gamma_singlet_qcd(
    order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
) -> [[[Complex<f64>; 2]; 2]; MAX_ORDER_QCD - 1] {
    if order_qcd >= 4 {
        panic!("Time-like beyond NNLO is not yet implemented");
    }
    let mut gamma_S = [[[Complex::<f64>::zero(); 2]; 2]; MAX_ORDER_QCD - 1];
    gamma_S[0] = as1::gamma_singlet(cache, nf);
    // NLO and beyond
    if order_qcd >= 2 {
        gamma_S[1] = as2::gamma_singlet(cache, nf);
    }
    // NNLO and beyond
    if order_qcd >= 3 {
        gamma_S[2] = as3::gamma_singlet(cache, nf);
    }
    gamma_S
}
