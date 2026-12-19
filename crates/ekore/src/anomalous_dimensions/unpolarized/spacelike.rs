//! The unpolarized, space-like anomalous dimensions.

use crate::constants::{
    ED2, EU2, MAX_ORDER_QCD, MAX_ORDER_QED, PID_NSM, PID_NSM_D, PID_NSM_U, PID_NSP, PID_NSP_D,
    PID_NSP_U, PID_NSV,
};
use crate::harmonics::cache::Cache;
use num::Zero;
use num::complex::Complex;
mod aem1;
mod aem2;
pub(crate) mod as1;
mod as1aem1;
pub(crate) mod as2;
pub(crate) mod as3;
mod as4;

/// Compute the tower of the unpolarized, space-like non-singlet anomalous dimensions.
///
/// This function computes the first `order_qcd` entries for the |PID| `mode` at the Mellin variable set in `cache` using `nf` light flavors.
/// `n3lo_variation = (ns_p, ns_m, ns_v)` is a list with three entries indicating which |N3LO| variation should
/// be used (if requested) for the given `mode`, where values `1` or `2` indicate the upper or lower bound respectively, while any other value
/// returns the central (averaged) value.
///
/// Returns an array of shape `(MAX_ORDER_QCD,)`. Only the first `order_qcd` entries
/// are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_s^2$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_s^3$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_S^4$ [\[Moch:2017uml\]][crate::bib::Moch2017uml]
///
/// # Panics
///
/// Panics if `order_qcd` is larger than the currently available order or `mode` is not a valid |PID|.
pub fn gamma_ns_qcd(
    order_qcd: usize,
    mode: u16,
    cache: &mut Cache,
    nf: u8,
    n3lo_variation: [u8; 3],
) -> [Complex<f64>; MAX_ORDER_QCD] {
    if order_qcd > MAX_ORDER_QCD {
        panic!("QCD beyond N3LO is not implemented");
    }
    let mut gamma_ns = [Complex::<f64>::zero(); MAX_ORDER_QCD];
    gamma_ns[0] = as1::gamma_ns(cache, nf);
    // NLO and beyond
    if order_qcd >= 2 {
        let gamma_ns_1 = match mode {
            PID_NSP => as2::gamma_nsp(cache, nf),
            // To fill the full valence vector in NNLO we need to add gamma_ns^1 explicitly here
            PID_NSM | PID_NSV => as2::gamma_nsm(cache, nf),
            _ => panic!("Unknown non-singlet sector element"),
        };
        gamma_ns[1] = gamma_ns_1
    }
    // NNLO and beyond
    if order_qcd >= 3 {
        let gamma_ns_2 = match mode {
            PID_NSP => as3::gamma_nsp(cache, nf),
            PID_NSM => as3::gamma_nsm(cache, nf),
            PID_NSV => as3::gamma_nsv(cache, nf),
            _ => panic!("Unknown non-singlet sector element"),
        };
        gamma_ns[2] = gamma_ns_2
    }
    // N3LO and beyond
    if order_qcd >= 4 {
        let gamma_ns_3 = match mode {
            PID_NSP => as4::gamma_nsp(cache, nf, n3lo_variation[0]),
            PID_NSM => as4::gamma_nsm(cache, nf, n3lo_variation[1]),
            PID_NSV => as4::gamma_nsv(cache, nf, n3lo_variation[2]),
            _ => panic!("Unknown non-singlet sector element"),
        };
        gamma_ns[3] = gamma_ns_3
    }
    gamma_ns
}

/// Compute the tower of the unpolarized, space-like singlet anomalous dimension matrices.
///
/// This function computes the first `order_qcd` entries at the Mellin variable set in `cache` using `nf` light flavors.
/// `n3lo_variation = (gg, gq, qg, qq)` is a list with four entries indicating which |N3LO| variation should be used
/// (if requested), where values `1` or `2` indicate the upper or lower bound respectively, while any other value
/// returns the central (averaged) value.
///
/// Returns an array of shape `(MAX_ORDER_QCD, 2, 2)`. Only the first `order_qcd`
/// entries along the outer axis are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_s^2$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_s^3$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_S^4$ [\[Falcioni:2024qpd\]][crate::bib::Falcioni2024qpd] [\[Falcioni:2024xyt\]][crate::bib::Falcioni2024xyt]
///   [\[Falcioni:2023luc\]][crate::bib::Falcioni2023luc] [\[Falcioni:2023vqq\]][crate::bib::Falcioni2023vqq]
///   [\[Moch:2017uml\]][crate::bib::Moch2017uml]
///
/// # Panics
///
/// Panics if `order_qcd` is larger than the currently available order.
pub fn gamma_singlet_qcd(
    order_qcd: usize,
    cache: &mut Cache,
    nf: u8,
    n3lo_variation: [u8; 4],
) -> [[[Complex<f64>; 2]; 2]; MAX_ORDER_QCD] {
    if order_qcd > MAX_ORDER_QCD {
        panic!("QCD beyond N3LO is not implemented");
    }
    let mut gamma_S = [[[Complex::<f64>::zero(); 2]; 2]; MAX_ORDER_QCD];
    gamma_S[0] = as1::gamma_singlet(cache, nf);
    // NLO and beyond
    if order_qcd >= 2 {
        gamma_S[1] = as2::gamma_singlet(cache, nf);
    }
    // NNLO and beyond
    if order_qcd >= 3 {
        gamma_S[2] = as3::gamma_singlet(cache, nf);
    }
    // N3LO and beyond
    if order_qcd >= 4 {
        gamma_S[3] = as4::gamma_singlet(cache, nf, n3lo_variation);
    }
    gamma_S
}

/// Compute the tower of the |QCD| x |QED| unpolarized, space-like non-singlet anomalous dimensions.
///
/// This function computes the first `order_qcd` and `order_qed` entries for the |PID| `mode` at the Mellin variable
/// set in `cache` using `nf` light flavors. `n3lo_variation = (ns_p, ns_m, ns_v)` is a list with three entries
/// indicating which |N3LO| variation should be used (if requested) for the given `mode`, where values `1` or `2`
/// indicate the upper or lower bound respectively, while any other value returns the central (averaged) value.
///
/// Returns an array of shape `(MAX_ORDER_QCD+1, MAX_ORDER_QED+1)`. The first
/// `order_qcd + 1` entries along the QCD axis and `order_qed + 1` along the QED axis
/// are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_{em}^1$ [\[Carrazza:2015dea\]][crate::bib::Carrazza2015dea]
/// - $a_{em}^2$ [\[deFlorian:2016gvk\]][crate::bib::deFlorian2016gvk]
/// - $a_s^1a_{em}^1$ [\[deFlorian:2015ujt\]][crate::bib::deFlorian2015ujt]
///
/// # Panics
///
/// Panics if `order_qcd` or `order_qed` is larger than the currently available order or `mode` is
/// not a valid |PID|.
pub fn gamma_ns_qed(
    order_qcd: usize,
    order_qed: usize,
    mode: u16,
    cache: &mut Cache,
    nf: u8,
    n3lo_variation: [u8; 3],
) -> [[Complex<f64>; MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1] {
    if order_qcd > MAX_ORDER_QCD {
        panic!("QCD beyond N3LO is not implemented");
    }
    if order_qed > MAX_ORDER_QED {
        panic!("QED beyond NLO is not implemented");
    }
    let mut gamma_ns = [[Complex::<f64>::zero(); MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1];

    // QCD corrections
    let qcd_mode = match mode {
        PID_NSP_U | PID_NSP_D => PID_NSP,
        PID_NSM_U | PID_NSM_D => PID_NSM,
        _ => mode,
    };
    let gamma_qcd = gamma_ns_qcd(order_qcd, qcd_mode, cache, nf, n3lo_variation);
    for j in 0..order_qcd {
        gamma_ns[1 + j][0] = gamma_qcd[j];
    }
    // QED corrections
    gamma_ns[0][1] = match mode {
        PID_NSP_U | PID_NSM_U => EU2 * aem1::gamma_ns(cache, nf),
        PID_NSP_D | PID_NSM_D => ED2 * aem1::gamma_ns(cache, nf),
        _ => panic!("Unknown non-singlet sector element"),
    };
    if order_qed >= 2 {
        gamma_ns[0][2] = match mode {
            PID_NSP_U => EU2 * aem2::gamma_nspu(cache, nf),
            PID_NSP_D => ED2 * aem2::gamma_nspd(cache, nf),
            PID_NSM_U => EU2 * aem2::gamma_nsmu(cache, nf),
            PID_NSM_D => ED2 * aem2::gamma_nsmd(cache, nf),
            _ => panic!("Unknown non-singlet sector element"),
        };
    }
    // QCDxQED corrections
    gamma_ns[1][1] = match mode {
        PID_NSP_U => EU2 * as1aem1::gamma_nsp(cache, nf),
        PID_NSP_D => ED2 * as1aem1::gamma_nsp(cache, nf),
        PID_NSM_U => EU2 * as1aem1::gamma_nsm(cache, nf),
        PID_NSM_D => ED2 * as1aem1::gamma_nsm(cache, nf),
        _ => panic!("Unknown non-singlet sector element"),
    };
    gamma_ns
}

/// Compute the tower of the |QCD| x |QED| unpolarized, space-like singlet anomalous dimensions matrices.
///
/// This function computes the first `order_qcd` and `order_qed` entries at the Mellin variable set in `cache` using `nf` light flavors.
/// `n3lo_variation = (gg, gq, qg, qq, ns_p, ns_m, ns_v)` is a list with seven entries indicating which |N3LO| variation should
/// be used (if requested), where values `1` or `2` indicate the upper or lower bound respectively, while any other value
/// returns the central (averaged) value.
///
/// Returns an array of shape `(MAX_ORDER_QCD+1, MAX_ORDER_QED+1, 4, 4)`. The first
/// `order_qcd + 1` entries along the QCD axis and `order_qed + 1` along the QED axis
/// are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_{em}^1$ [\[Carrazza:2015dea\]][crate::bib::Carrazza2015dea]
/// - $a_s^2$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_{em}^2$ [\[deFlorian:2016gvk\]][crate::bib::deFlorian2016gvk]
/// - $a_s^1a_{em}^1$ [\[deFlorian:2015ujt\]][crate::bib::deFlorian2015ujt]
/// - $a_s^3$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_S^4$ [\[Falcioni:2024qpd\]][crate::bib::Falcioni2024qpd] [\[Falcioni:2024xyt\]][crate::bib::Falcioni2024xyt]
///   [\[Falcioni:2023luc\]][crate::bib::Falcioni2023luc] [\[Falcioni:2023vqq\]][crate::bib::Falcioni2023vqq]
///   [\[Moch:2017uml\]][crate::bib::Moch2017uml]
///
/// # Panics
///
/// Panics if `order_qcd` or `order_qed` is larger than the currently available order.
pub fn gamma_singlet_qed(
    order_qcd: usize,
    order_qed: usize,
    cache: &mut Cache,
    nf: u8,
    n3lo_variation: [u8; 7],
) -> [[[[Complex<f64>; 4]; 4]; MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1] {
    if order_qcd > MAX_ORDER_QCD {
        panic!("QCD beyond N3LO is not implemented");
    }
    if order_qed > MAX_ORDER_QED {
        panic!("QED beyond NLO is not implemented");
    }
    let mut gamma_s = [[[[Complex::<f64>::zero(); 4]; 4]; MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1];

    // QCD corrections
    let gamma_qcd_s = gamma_singlet_qcd(
        order_qcd,
        cache,
        nf,
        n3lo_variation[0..4].try_into().unwrap(),
    );
    let gamma_qcd_nsp = gamma_ns_qcd(
        order_qcd,
        PID_NSP,
        cache,
        nf,
        n3lo_variation[4..7].try_into().unwrap(),
    );
    for j in 0..order_qcd {
        let s = gamma_qcd_s[j];
        gamma_s[1 + j][0] = [
            [
                s[1][1],
                Complex::<f64>::zero(),
                s[1][0],
                Complex::<f64>::zero(),
            ],
            [
                Complex::<f64>::zero(),
                Complex::<f64>::zero(),
                Complex::<f64>::zero(),
                Complex::<f64>::zero(),
            ],
            [
                s[0][1],
                Complex::<f64>::zero(),
                s[0][0],
                Complex::<f64>::zero(),
            ],
            [
                Complex::<f64>::zero(),
                Complex::<f64>::zero(),
                Complex::<f64>::zero(),
                gamma_qcd_nsp[j],
            ],
        ];
    }
    // QED corrections
    gamma_s[0][1] = aem1::gamma_singlet(cache, nf);
    if order_qed >= 2 {
        gamma_s[0][2] = aem2::gamma_singlet(cache, nf);
    }
    // QCDxQED corrections
    gamma_s[1][1] = as1aem1::gamma_singlet(cache, nf);
    gamma_s
}

/// Compute the tower of the |QCD| x |QED| unpolarized, space-like valence anomalous dimensions matrices.
///
/// This function computes the first `order_qcd` and `order_qed` entries at the Mellin variable set in `cache` using `nf` light flavors.
/// `n3lo_variation = (ns_p, ns_m, ns_v)` is a list with three entries indicating which |N3LO| variation should be used (if requested),
/// where values `1` or `2` indicate the upper or lower bound respectively, while any other value returns the central (averaged) value.
///
/// Returns an array of shape `(MAX_ORDER_QCD+1, MAX_ORDER_QED+1, 2, 2)`. The first
/// `order_qcd + 1` entries along the QCD axis and `order_qed + 1` along the QED axis
/// are filled; remaining slots are zero.
///
/// # Available perturbative orders:
///
/// - $a_s^1$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_{em}^1$ [\[Carrazza:2015dea\]][crate::bib::Carrazza2015dea]
/// - $a_s^2$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_{em}^2$ [\[deFlorian:2016gvk\]][crate::bib::deFlorian2016gvk]
/// - $a_s^1a_{em}^1$ [\[deFlorian:2015ujt\]][crate::bib::deFlorian2015ujt]
/// - $a_s^3$ [\[Moch:2004pa\]][crate::bib::Moch2004pa] [\[Vogt:2004mw\]](crate::bib::Vogt2004mw)
/// - $a_S^4$ [\[Moch:2017uml\]][crate::bib::Moch2017uml]
///
/// # Panics
///
/// Panics if `order_qcd` or `order_qed` is larger than the currently available order.
pub fn gamma_valence_qed(
    order_qcd: usize,
    order_qed: usize,
    cache: &mut Cache,
    nf: u8,
    n3lo_variation: [u8; 3],
) -> [[[[Complex<f64>; 2]; 2]; MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1] {
    if order_qcd > MAX_ORDER_QCD {
        panic!("QCD beyond N3LO is not implemented");
    }
    if order_qed > MAX_ORDER_QED {
        panic!("QED beyond NLO is not implemented");
    }
    let mut gamma_v = [[[[Complex::<f64>::zero(); 2]; 2]; MAX_ORDER_QED + 1]; MAX_ORDER_QCD + 1];

    // QCD corrections
    let gamma_qcd_nsv = gamma_ns_qcd(order_qcd, PID_NSV, cache, nf, n3lo_variation);
    let gamma_qcd_nsm = gamma_ns_qcd(order_qcd, PID_NSM, cache, nf, n3lo_variation);
    for j in 0..order_qcd {
        gamma_v[1 + j][0] = [
            [gamma_qcd_nsv[j], Complex::<f64>::zero()],
            [Complex::<f64>::zero(), gamma_qcd_nsm[j]],
        ];
    }
    // QED corrections
    gamma_v[0][1] = aem1::gamma_valence(cache, nf);
    if order_qed >= 2 {
        gamma_v[0][2] = aem2::gamma_valence(cache, nf);
    }
    // QCDxQED corrections
    gamma_v[1][1] = as1aem1::gamma_valence(cache, nf);
    gamma_v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assert_approx_eq_cmplx, assert_approx_eq_cmplx_1d, assert_approx_eq_cmplx_2d, cmplx,
    };
    use num::complex::Complex;

    #[test]
    fn test_gamma_ns_qcd() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(1., 0.);
        let mut cache = Cache::new(N);
        let n3lo_variation: [u8; 3] = [0, 0, 0];
        assert_approx_eq_cmplx!(
            f64,
            gamma_ns_qcd(3, PID_NSP, &mut cache, NF, n3lo_variation)[0],
            cmplx!(0., 0.),
            epsilon = 1e-14
        );

        assert_approx_eq_cmplx_1d!(
            f64,
            gamma_ns_qcd(2, PID_NSM, &mut cache, NF, n3lo_variation),
            [cmplx!(0., 0.); 2],
            2,
            epsilon = 2e-6
        );

        assert_approx_eq_cmplx_1d!(
            f64,
            gamma_ns_qcd(3, PID_NSM, &mut cache, NF, n3lo_variation),
            [cmplx!(0., 0.); 3],
            3,
            epsilon = 2e-4
        );

        assert_approx_eq_cmplx_1d!(
            f64,
            gamma_ns_qcd(3, PID_NSV, &mut cache, NF, n3lo_variation),
            [cmplx!(0., 0.); 3],
            3,
            epsilon = 8e-4
        );

        let gamma_nsp = gamma_ns_qcd(4, PID_NSP, &mut cache, NF, n3lo_variation);
        assert!(gamma_nsp.iter().any(|x| x.norm() > 1e-6));
    }

    #[test]
    #[should_panic(expected = "QCD beyond N3LO is not implemented")]
    fn test_gamma_ns_qcd_order5_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_ns_qcd(5, PID_NSP, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    #[should_panic(expected = "QCD beyond N3LO is not implemented")]
    fn test_gamma_singlet_qcd_order5_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_singlet_qcd(5, &mut cache, NF, [0u8; 4]);
    }

    #[test]
    fn test_gamma_ns_qed() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(1., 0.);
        let mut cache = Cache::new(N);
        let n3lo_variation: [u8; 3] = [0, 0, 0];

        // ns-
        for pid in [PID_NSM_U, PID_NSM_D] {
            assert_approx_eq_cmplx_2d!(
                f64,
                gamma_ns_qed(1, 1, pid, &mut cache, NF, n3lo_variation),
                [[cmplx!(0., 0.); 2]; 2],
                2,
                epsilon = 1e-5
            );
        }

        // ns+
        for pid in [PID_NSP_U, PID_NSP_D] {
            // as^0 a^0 must be trivial
            assert_approx_eq_cmplx!(
                f64,
                gamma_ns_qed(1, 1, pid, &mut cache, NF, n3lo_variation)[0][0],
                cmplx!(0., 0.)
            );
            assert_approx_eq_cmplx!(
                f64,
                gamma_ns_qed(1, 1, pid, &mut cache, NF, n3lo_variation)[0][1],
                cmplx!(0., 0.),
                epsilon = 1e-5
            );
        }

        // aem2 + as1aem1
        for pid in [PID_NSM_U, PID_NSM_D] {
            let g = gamma_ns_qed(1, 2, pid, &mut cache, NF, n3lo_variation);
            for row in g.iter().take(2) {
                assert_approx_eq_cmplx_1d!(f64, row, [cmplx!(0., 0.); 3], 3, epsilon = 1e-5);
            }
        }

        // as2
        for pid in [PID_NSM_U, PID_NSM_D] {
            let g = gamma_ns_qed(2, 1, pid, &mut cache, NF, n3lo_variation);
            for row in g.iter().take(3) {
                assert_approx_eq_cmplx_1d!(f64, row, [cmplx!(0., 0.); 2], 2, epsilon = 1e-5);
            }
        }

        // as3
        for pid in [PID_NSM_U, PID_NSM_D] {
            let g = gamma_ns_qed(3, 1, pid, &mut cache, NF, n3lo_variation);
            for row in g.iter().take(4) {
                assert_approx_eq_cmplx_1d!(f64, row, [cmplx!(0., 0.); 2], 2, epsilon = 1e-3);
            }
        }
    }

    #[test]
    #[should_panic(expected = "QCD beyond N3LO is not implemented")]
    fn test_gamma_ns_qed_qcd_order5_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_ns_qed(5, 1, PID_NSP_U, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    #[should_panic(expected = "QED beyond NLO is not implemented")]
    fn test_gamma_ns_qed_qed_order3_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_ns_qed(1, 3, PID_NSP_U, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    #[should_panic(expected = "Unknown non-singlet sector element")]
    fn test_unknown_pid_panics() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        // PID 10106 is not a valid non-singlet mode
        gamma_ns_qed(2, 0, 10106, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    fn test_gamma_valence_qed() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        let n3lo_variation: [u8; 3] = [0, 0, 0];

        let g = gamma_valence_qed(3, 2, &mut cache, NF, n3lo_variation);
        // as^0 a^0 must be trivial
        assert_approx_eq_cmplx_2d!(f64, g[0][0], [[cmplx!(0., 0.); 2]; 2], 2);
        // reference from Python side
        assert_approx_eq_cmplx_2d!(
            f64,
            g[3][0],
            [
                [cmplx!(459.646893789751, 0.), cmplx!(0., 0.)],
                [cmplx!(0., 0.), cmplx!(437.60340375, 0.)]
            ],
            2,
            epsilon = 1e-5
        );
    }

    #[test]
    #[should_panic(expected = "QCD beyond N3LO is not implemented")]
    fn test_gamma_valence_qed_qcd_order5_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_valence_qed(5, 1, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    #[should_panic(expected = "QED beyond NLO is not implemented")]
    fn test_gamma_valence_qed_qed_order3_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_valence_qed(1, 3, &mut cache, NF, [0u8; 3]);
    }

    #[test]
    fn test_gamma_singlet_qed() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        let n3lo_variation: [u8; 7] = [0, 0, 0, 0, 0, 0, 0];
        let g = gamma_singlet_qed(3, 2, &mut cache, NF, n3lo_variation);
        // as^0 a^0 must be trivial
        assert_approx_eq_cmplx_2d!(f64, g[0][0], [[cmplx!(0., 0.); 4]; 4], 4);

        // reference from Python side
        assert_approx_eq_cmplx_2d!(
            f64,
            g[3][0],
            [
                [
                    cmplx!(3.857918949669738, 0.),
                    cmplx!(0., 0.),
                    cmplx!(-290.42193908689745, 0.),
                    cmplx!(0., 0.)
                ],
                [
                    cmplx!(0., 0.),
                    cmplx!(0., 0.),
                    cmplx!(0., 0.),
                    cmplx!(0., 0.)
                ],
                [
                    cmplx!(-3.859554320251334, 0.),
                    cmplx!(0., 0.),
                    cmplx!(290.4252052962147, 0.),
                    cmplx!(0., 0.)
                ],
                [
                    cmplx!(0., 0.),
                    cmplx!(0., 0.),
                    cmplx!(0., 0.),
                    cmplx!(448.0752570151872, 0.)
                ]
            ],
            4,
            epsilon = 1e-5
        );
    }

    #[test]
    #[should_panic(expected = "QCD beyond N3LO is not implemented")]
    fn test_gamma_singlet_qed_qcd_order5_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_singlet_qed(5, 1, &mut cache, NF, [0u8; 7]);
    }

    #[test]
    #[should_panic(expected = "QED beyond NLO is not implemented")]
    fn test_gamma_singlet_qed_qed_order3_panics() {
        const NF: u8 = 4;
        const N: Complex<f64> = cmplx!(1.234, 0.);
        let mut cache = Cache::new(N);
        gamma_singlet_qed(1, 3, &mut cache, NF, [0u8; 7]);
    }

    #[test]
    fn test_dim_singlet() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        let g = gamma_singlet_qed(3, 2, &mut cache, NF, [0u8; 7]);
        assert_eq!(g.len(), MAX_ORDER_QCD + 1);
        assert_eq!(g[0].len(), MAX_ORDER_QED + 1);
        assert_eq!(g[0][0].len(), 4);
        assert_eq!(g[0][0][0].len(), 4);
    }

    #[test]
    fn test_dim_valence() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        let g = gamma_valence_qed(3, 2, &mut cache, NF, [0u8; 3]);
        assert_eq!(g.len(), MAX_ORDER_QCD + 1);
        assert_eq!(g[0].len(), MAX_ORDER_QED + 1);
        assert_eq!(g[0][0].len(), 2);
        assert_eq!(g[0][0][0].len(), 2);
    }

    #[test]
    fn test_dim_nsp() {
        const NF: u8 = 3;
        const N: Complex<f64> = cmplx!(2., 0.);
        let mut cache = Cache::new(N);
        let g = gamma_ns_qed(3, 2, PID_NSP_U, &mut cache, NF, [0u8; 3]);
        assert_eq!(g.len(), MAX_ORDER_QCD + 1);
        assert_eq!(g[0].len(), MAX_ORDER_QED + 1);
        let g = gamma_ns_qed(3, 2, PID_NSP_D, &mut cache, NF, [0u8; 3]);
        assert_eq!(g.len(), MAX_ORDER_QCD + 1);
        assert_eq!(g[0].len(), MAX_ORDER_QED + 1);
    }
}
