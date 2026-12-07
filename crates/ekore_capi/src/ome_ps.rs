//! Polarized space-like heavy-flavor matching through two loops.
#![allow(non_snake_case)]
use crate::{Cache, ComplexF64};
use ekore::harmonics::cache::Cache as EkoreCache;
use ekore::operator_matrix_elements::polarized::spacelike;

/// Required length of `result` for [`ome_ps_A_singlet`].
///
/// # Parameters
/// * `matching_order_qcd`: The QCD matching order (0, 1 or 2).
///
/// # Returns
/// * Number of [`ComplexF64`] elements, or zero for an empty or unsupported order.
#[unsafe(no_mangle)]
pub extern "C" fn ome_ps_A_singlet_result_len(matching_order_qcd: usize) -> usize {
    result_len_body!(matching_order_qcd > 2, matching_order_qcd * 9)
}

/// Compute the tower of polarized singlet |OME|.
/// Null pointers and empty or unsupported orders leave the output untouched.
///
/// # Safety
/// * For a nonempty write, `cache` must be a live, exclusively accessible handle from [`crate::cache_new`].
/// * `result` must be aligned, disjoint from `cache`, and writable for
///   [`ome_ps_A_singlet_result_len`] contiguous [`ComplexF64`] elements.
///
/// # Parameters
/// * `matching_order_qcd`: The QCD matching order (0, 1 or 2).
/// * `cache`: Harmonic sums at the desired Mellin moment.
/// * `nf`: Number of active flavors below the threshold.
/// * `L`: Logarithm of the squared factorization scale divided by the squared heavy-quark mass.
/// * `result`: Row-major output of shape `(matching_order_qcd, 3, 3)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ome_ps_A_singlet(
    matching_order_qcd: usize,
    cache: *mut Cache,
    nf: u8,
    L: f64,
    result: *mut ComplexF64,
) {
    ome_matrix_body!(
        matching_order_qcd,
        cache.cast::<EkoreCache>(),
        nf,
        L,
        result,
        ome_ps_A_singlet_result_len,
        spacelike::A_singlet
    )
}

/// Required length of `result` for [`ome_ps_A_non_singlet`].
///
/// # Parameters
/// * `matching_order_qcd`: The QCD matching order (0, 1 or 2).
///
/// # Returns
/// * Number of [`ComplexF64`] elements, or zero for an empty or unsupported order.
#[unsafe(no_mangle)]
pub extern "C" fn ome_ps_A_non_singlet_result_len(matching_order_qcd: usize) -> usize {
    result_len_body!(matching_order_qcd > 2, matching_order_qcd * 4)
}

/// Compute the tower of polarized non-singlet |OME|.
/// Null pointers and empty or unsupported orders leave the output untouched.
///
/// # Safety
/// * For a nonempty write, `cache` must be a live, exclusively accessible handle from [`crate::cache_new`].
/// * `result` must be aligned, disjoint from `cache`, and writable for
///   [`ome_ps_A_non_singlet_result_len`] contiguous [`ComplexF64`] elements.
///
/// # Parameters
/// * `matching_order_qcd`: The QCD matching order (0, 1 or 2).
/// * `cache`: Harmonic sums at the desired Mellin moment.
/// * `nf`: Number of active flavors below the threshold.
/// * `L`: Logarithm of the squared factorization scale divided by the squared heavy-quark mass.
/// * `result`: Row-major output of shape `(matching_order_qcd, 2, 2)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ome_ps_A_non_singlet(
    matching_order_qcd: usize,
    cache: *mut Cache,
    nf: u8,
    L: f64,
    result: *mut ComplexF64,
) {
    ome_matrix_body!(
        matching_order_qcd,
        cache.cast::<EkoreCache>(),
        nf,
        L,
        result,
        ome_ps_A_non_singlet_result_len,
        spacelike::A_non_singlet
    )
}
