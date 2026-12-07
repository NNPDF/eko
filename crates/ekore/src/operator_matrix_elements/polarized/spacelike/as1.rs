//! |NLO| |QCD|.

use num::{Zero, complex::Complex};

use crate::anomalous_dimensions::polarized::spacelike::as1::gamma_qg;
use crate::harmonics::cache::Cache;
use crate::operator_matrix_elements::unpolarized::spacelike::as1::A_gg;

/// Compute the polarized singlet |OME|.
///
/// Implements Eqs. (104) and (186) of [\[Bierenbaum:2022biv\]](crate::bib::Bierenbaum2022biv).
pub(super) fn A_singlet(c: &mut Cache, nf: u8, L: f64) -> [[Complex<f64>; 3]; 3] {
    let zero = Complex::zero();
    [
        [A_gg(c, nf, L), zero, zero],
        [zero; 3],
        [-L * gamma_qg(c, 1), zero, zero],
    ]
}
