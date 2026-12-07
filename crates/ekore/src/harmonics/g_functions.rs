//! Auxilary functions for harmonics sums of weight = 3,4.

use crate::constants::ZETA2;
use crate::harmonics::cache::{Cache, K};
use num::{Zero, complex::Complex};

/// Compute the Mellin transform of $\text{Li}_2(x)/(1+x)$.
///
/// This function appears in the analytic continuation of the harmonic sum
/// $S_{-2,1}(N)$ which in turn appears in the NLO anomalous dimension.
///
/// We use the name from [\[MuselliPhD\]](crate::bib::MuselliPhD), but not his implementation - rather we use the
/// Pegasus [\[Vogt:2004ns\]](crate::bib::Vogt2004ns) implementation.
pub(super) fn g3(c: &mut Cache) -> Complex<f64> {
    mellin_g3(c.n(), c.get(K::S1))
}

/// Shift the PEGASUS approximation by one Mellin moment.
/// For the exact integral, adding the two adjacent moments cancels the
/// denominator $1+x$, giving $g_3(N)+g_3(N+1)=\zeta_2/N-S_1(N)/N^2$.
/// The polynomial approximation obeys this identity only to its fit accuracy.
/// Shift its terms directly to retain the same approximation at both moments.
pub(super) fn g3p1(c: &mut Cache) -> Complex<f64> {
    mellin_g3(c.n() + 1., c.get(K::S1p1))
}

fn mellin_g3(N: Complex<f64>, mut S1: Complex<f64>) -> Complex<f64> {
    const CS: [f64; 7] = [
        1.0000e0, -0.9992e0, 0.9851e0, -0.9005e0, 0.6621e0, -0.3174e0, 0.0699e0,
    ];
    let mut g3 = Complex::zero();
    for (j, coefficient) in CS.iter().enumerate() {
        let Nj = N + j as f64;
        g3 += *coefficient * ((ZETA2 - S1 / Nj) / Nj);
        S1 += 1. / (Nj + 1.);
    }
    g3
}

#[cfg(test)]
mod tests {
    use crate::harmonics::cache::{Cache, K};
    use crate::{assert_approx_eq_cmplx, cmplx};
    use num::complex::Complex;

    #[test]
    fn shifted_moment() {
        for n in [cmplx!(1., 0.), cmplx!(2., 0.75), cmplx!(-1., 1e-4)] {
            let mut c = Cache::new(n);
            let shifted = Cache::new(n + 1.).get(K::G3);
            assert_approx_eq_cmplx!(f64, c.get(K::G3p1), shifted, epsilon = 1e-13);
        }
    }

    #[test]
    fn test_mellin_g3() {
        const NS: [Complex<f64>; 3] = [cmplx!(1.0, 0.0), cmplx!(2.0, 0.0), cmplx!(1.0, 1.0)];
        // NIntegrate[x^({1, 2, 1 + I} - 1) PolyLog[2, x]/(1 + x), {x, 0, 1}]
        const REFVALS: [Complex<f64>; 3] = [
            cmplx!(0.3888958462, 0.),
            cmplx!(0.2560382207, 0.),
            cmplx!(0.3049381491, -0.1589060625),
        ];
        for it in NS.iter().enumerate() {
            let n = *it.1;
            let mut c = Cache::new(n);
            let refval = REFVALS[it.0];
            let g3 = c.get(K::G3);
            assert_approx_eq_cmplx!(f64, g3, refval, epsilon = 1e-6);
        }
    }
}
