//! |LO| |QCD|.

use num::complex::Complex;

use crate::constants::{CA, CF};
use crate::harmonics::cache::{Cache, K};

/// Compute the |LO| quark-quark anomalous dimension.
pub(super) fn gamma_qq(c: &mut Cache, _nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    CF * (-3.0 + (4.0 * S1) - 2.0 / (N * (N + 1.0)))
}

/// Compute the |LO| quark-gluon anomalous dimension.
pub(super) fn gamma_qg(c: &mut Cache, _nf: u8) -> Complex<f64> {
    let N = c.n();
    -(N.powu(2) + N + 2.0) / (N * (N + 1.0) * (N + 2.0))
}

/// Compute the |LO| gluon-quark anomalous dimension.
pub(super) fn gamma_gq(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    -4.0 * (nf as f64) * CF * (N.powu(2) + N + 2.0) / (N * (N - 1.0) * (N + 1.0))
}

/// Compute the |LO| gluon-gluon anomalous dimension.
pub(super) fn gamma_gg(c: &mut Cache, nf: u8) -> Complex<f64> {
    let N = c.n();
    let S1 = c.get(K::S1);
    (2.0 * (nf as f64) - 11.0 * CA) / 3.0
        + 4.0 * CA * (S1 - 1.0 / (N * (N - 1.0)) - 1.0 / ((N + 1.0) * (N + 2.0)))
}

/// Compute the |LO| non-singlet anomalous dimension.
pub(super) fn gamma_ns(c: &mut Cache, nf: u8) -> Complex<f64> {
    gamma_qq(c, nf)
}

/// Compute the |LO| singlet anomalous dimension matrix.
pub(super) fn gamma_singlet(c: &mut Cache, nf: u8) -> [[Complex<f64>; 2]; 2] {
    [
        [gamma_qq(c, nf), gamma_gq(c, nf)],
        [gamma_qg(c, nf), gamma_gg(c, nf)],
    ]
}
