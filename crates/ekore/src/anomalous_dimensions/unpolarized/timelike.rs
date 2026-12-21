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
/// - $a_s^1$ [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// - $a_s^2$ [\[Gluck:1992zx\]][crate::bib::Gluck1992zx]
/// - $a_s^3$ [\[Mitov:2006ic\]][crate::bib::Mitov2006ic]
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
/// - $a_s^1$ [\[Mitov:2006wy\]][crate::bib::Mitov2006wy] [\[Gluck:1992zx\]][crate::bib::Gluck1992zx]
/// - $a_s^2$ [\[Gluck:1992zx\]][crate::bib::Gluck1992zx] [\[Mitov:2006wy\]][crate::bib::Mitov2006wy]
/// - $a_s^3$ [\[Mitov:2006ic\]][crate::bib::Mitov2006ic] [\[Moch:2007tx\]][crate::bib::Moch2007tx] [\[Almasy:2011eq\]][crate::bib::Almasy2011eq]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assert_approx_eq_cmplx, assert_approx_eq_cmplx_1d, assert_approx_eq_cmplx_2d, cmplx,
    };
    use num::complex::Complex;

    #[test]
    fn test_shapes() {
        const NF: u8 = 5;
        const N: Complex<f64> = cmplx!(2., 0.);
        for order_qcd in 1..=3usize {
            let mut cache = Cache::new(N);
            for mode in [PID_NSP, PID_NSM, PID_NSV] {
                let gamma_ns = gamma_ns_qcd(order_qcd, mode, &mut cache, NF);
                assert_eq!(gamma_ns.len(), MAX_ORDER_QCD - 1);
                // slots beyond order_qcd must be zero
                for item in gamma_ns.iter().skip(order_qcd) {
                    assert_approx_eq_cmplx!(f64, *item, cmplx!(0., 0.));
                }
            }
            let gamma_s = gamma_singlet_qcd(order_qcd, &mut cache, NF);
            assert_eq!(gamma_s.len(), MAX_ORDER_QCD - 1);
            assert_eq!(gamma_s[0].len(), 2);
            assert_eq!(gamma_s[0][0].len(), 2);
            // slots beyond order_qcd must be zero
            for item in gamma_s.iter().skip(order_qcd) {
                assert_approx_eq_cmplx_2d!(f64, item, [[cmplx!(0., 0.); 2]; 2], 2);
            }
        }
    }

    #[test]
    fn test_gamma_ns_qcd() {
        const NF: u8 = 5;
        let mut c1 = Cache::new(cmplx!(1., 0.));

        // NSP tower at N = 1
        assert_approx_eq_cmplx_1d!(
            f64,
            gamma_ns_qcd(3, PID_NSP, &mut c1, NF),
            [
                cmplx!(0., 0.),
                cmplx!(1.278774602, 0.),
                cmplx!(60.770703587, 0.),
            ],
            3,
            epsilon = 1e-7
        );

        // NSM tower at N = 1
        assert_approx_eq_cmplx_1d!(
            f64,
            gamma_ns_qcd(3, PID_NSM, &mut c1, NF),
            [
                cmplx!(0., 0.),
                cmplx!(1.585785642e-06, 0.),
                cmplx!(0.000593360, 0.),
            ],
            3,
            epsilon = 1e-7
        );

        // NSV tower at N = 2 (NLO uses gamma_nsm, NNLO uses gamma_nsv)
        let mut c2 = Cache::new(cmplx!(2., 0.));
        let gamma_nsv = gamma_ns_qcd(3, PID_NSV, &mut c2, NF);
        assert_approx_eq_cmplx!(f64, gamma_nsv[0], as1::gamma_ns(&mut c2, NF));
        assert_approx_eq_cmplx!(f64, gamma_nsv[1], as2::gamma_nsm(&mut c2, NF));
        assert_approx_eq_cmplx!(f64, gamma_nsv[2], cmplx!(114.338228278, 0.), epsilon = 1e-7);
    }

    #[test]
    fn test_gamma_singlet_qcd() {
        const NF: u8 = 5;
        let mut cache = Cache::new(cmplx!(2., 0.));
        let gamma_s = gamma_singlet_qcd(3, &mut cache, NF);

        // LO
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[0][1][0],
            cmplx!(-1.0 / 3.0, 0.),
            epsilon = 1e-12
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[0][1][1],
            cmplx!(10.0 / 3.0, 0.),
            epsilon = 1e-12
        );

        // NLO
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[1][0][1],
            cmplx!(-307.172330861, 0.),
            epsilon = 1e-7
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[1][1][0],
            cmplx!(4.394040436, 0.),
            epsilon = 1e-7
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[1][1][1],
            cmplx!(-43.940429621, 0.),
            epsilon = 1e-7
        );

        // NNLO
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[2][0][1],
            cmplx!(2511.568156988, 0.),
            epsilon = 1e-7
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[2][1][0],
            cmplx!(-61.228237020, 0.),
            epsilon = 1e-7
        );
        assert_approx_eq_cmplx!(
            f64,
            gamma_s[2][1][1],
            cmplx!(612.286143736, 0.),
            epsilon = 1e-7
        );
    }

    #[test]
    #[should_panic(expected = "Unknown non-singlet sector element")]
    fn test_unknown_pid_panics() {
        use crate::constants::PID_NSM_U;
        const NF: u8 = 5;
        let mut cache = Cache::new(cmplx!(1.234, 0.));
        // PID_NSM_U (10202) is not a valid mode for time-like non-singlet
        gamma_ns_qcd(2, PID_NSM_U, &mut cache, NF);
    }

    #[test]
    #[should_panic(expected = "Time-like beyond NNLO is not yet implemented")]
    fn test_gamma_ns_order4_panics() {
        const NF: u8 = 5;
        let mut cache = Cache::new(cmplx!(1.234, 0.));
        gamma_ns_qcd(4, PID_NSM, &mut cache, NF);
    }

    #[test]
    #[should_panic(expected = "Time-like beyond NNLO is not yet implemented")]
    fn test_gamma_singlet_order4_panics() {
        const NF: u8 = 5;
        let mut cache = Cache::new(cmplx!(2.345, 0.));
        gamma_singlet_qcd(4, &mut cache, NF);
    }
}
