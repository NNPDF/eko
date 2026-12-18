//! |NLO| |QCD|.

use num::Zero;
use num::complex::Complex;

use crate::cmplx;
use crate::constants::CF;
use crate::harmonics::cache::Cache;

/// Compute the |NLO| heavy-gluon |OME|.
pub(super) fn A_hg(c: &mut Cache, _nf: u8, L: f64) -> Complex<f64> {
    let N = c.n();
    2.0 * CF
        * ((2.0 + N + N.powu(2)) / (N * (N.powu(2) - 1.0)) * (L - 1.0) + 4.0 / (N - 1.0).powu(2)
            - 4.0 / N.powu(2)
            + 2.0 / (N + 1.0).powu(2))
}

/// Compute the |NLO| gluon-gluon |OME|.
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
