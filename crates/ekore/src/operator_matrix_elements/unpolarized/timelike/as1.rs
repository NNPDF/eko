//! |NLO| |QCD|.

use num::Zero;
use num::complex::Complex;

use crate::cmplx;
use crate::constants::CF;
use crate::harmonics::cache::Cache;

/// Compute the |NLO| heavy-gluon |OME|.
///
/// Implements Eq. (27) of [\[Cacciari:2005ry\]][crate::bib::Cacciari2005ry].
pub(super) fn A_hg(c: &mut Cache, _nf: u8, L: f64) -> Complex<f64> {
    let N = c.n();
    2.0 * CF
        * ((2.0 + N + N.powu(2)) / (N * (N.powu(2) - 1.0)) * (L - 1.0) + 4.0 / (N - 1.0).powu(2)
            - 4.0 / N.powu(2)
            + 2.0 / (N + 1.0).powu(2))
}

/// Compute the |NLO| gluon-gluon |OME|.
///
/// Implements the Mellin transform of Eq. (24) of [\[Cacciari:2005ry\]][crate::bib::Cacciari2005ry].
pub(super) fn A_gg(_c: &mut Cache, _nf: u8, L: f64) -> Complex<f64> {
    cmplx!(-2.0 / 3.0 * L, 0.0)
}

/// Compute the |NLO| singlet |OME|.
pub(super) fn A_singlet(c: &mut Cache, nf: u8, L: f64) -> [[Complex<f64>; 3]; 3] {
    [
        [
            A_gg(c, nf, L),
            Complex::<f64>::zero(),
            Complex::<f64>::zero(),
        ],
        [
            Complex::<f64>::zero(),
            Complex::<f64>::zero(),
            Complex::<f64>::zero(),
        ],
        [
            A_hg(c, nf, L),
            Complex::<f64>::zero(),
            Complex::<f64>::zero(),
        ],
    ]
}

/// Compute the |NLO| non-singlet |OME|.
pub(super) fn A_ns(_c: &mut Cache, _nf: u8, _L: f64) -> [[Complex<f64>; 2]; 2] {
    [[Complex::<f64>::zero(); 2]; 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonics::cache::Cache;
    use crate::{assert_approx_eq_cmplx, assert_approx_eq_cmplx_2d, cmplx};
    use num::complex::Complex;

    const NF: u8 = 5;

    #[test]
    fn test_A_hg() {
        let cases = [
            (cmplx!(1., 1.), 1.0, cmplx!(-752.0 / 75.0, 112.0 / 25.0)),
            (
                cmplx!(2., 2.),
                2.0,
                cmplx!(-3268.0 / 4225.0, -24872.0 / 12675.0),
            ),
            (
                cmplx!(3., 3.),
                3.0,
                cmplx!(437984.0 / 950625.0, -4829264.0 / 2851875.0),
            ),
        ];
        for (n, l, expected) in cases {
            let mut c = Cache::new(n);
            assert_approx_eq_cmplx!(f64, A_hg(&mut c, NF, l), expected, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_A_gg() {
        let cases = [(1.0, -2.0 / 3.0), (2.0, -4.0 / 3.0), (3.0, -2.0)];
        let mut c = Cache::new(cmplx!(2., 0.));
        for (l, expected) in cases {
            assert_approx_eq_cmplx!(
                f64,
                A_gg(&mut c, NF, l),
                cmplx!(expected, 0.),
                epsilon = 1e-14
            );
        }
    }

    #[test]
    fn test_A_singlet_and_ns() {
        let mut c = Cache::new(cmplx!(1., 1.));
        let a_s = A_singlet(&mut c, NF, 1.0);
        let expected_s = [
            [cmplx!(-2.0 / 3.0, 0.), cmplx!(0., 0.), cmplx!(0., 0.)],
            [cmplx!(0., 0.), cmplx!(0., 0.), cmplx!(0., 0.)],
            [
                cmplx!(-752.0 / 75.0, 112.0 / 25.0),
                cmplx!(0., 0.),
                cmplx!(0., 0.),
            ],
        ];
        assert_approx_eq_cmplx_2d!(f64, a_s, expected_s, 3, epsilon = 1e-12);

        let a_ns = A_ns(&mut c, NF, 1.0);
        assert_approx_eq_cmplx_2d!(f64, a_ns, [[cmplx!(0., 0.); 2]; 2], 2, epsilon = 1e-14);
    }
}
