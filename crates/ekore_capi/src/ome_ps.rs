//! Polarized space-like heavy-flavor matching through two loops.
#![allow(non_snake_case)]
use crate::{Cache, ComplexF64};
use ekore::harmonics::cache::Cache as EkoreCache;
use ekore::operator_matrix_elements::polarized::spacelike;

/// Number of complex elements required for a singlet tower through the given order.
/// Returns zero for an empty tower or an order above two.
#[unsafe(no_mangle)]
pub extern "C" fn ome_ps_A_singlet_result_len(matching_order_qcd: usize) -> usize {
    result_len_body!(
        matching_order_qcd > spacelike::MAX_MATCHING_ORDER,
        matching_order_qcd * 9
    )
}

/// Write the polarized singlet matching tower in row-major order, with shape
/// `(matching_order_qcd, 3, 3)`. The cache sets the Mellin moment, `nf` counts
/// light flavors below threshold, and `L` is the logarithm of the squared
/// factorization scale divided by the squared heavy-quark mass.
/// Null pointers and orders outside 1..=2 leave the buffer untouched.
///
/// # Safety
/// For a nonempty write, `cache` must be a live, exclusively accessible handle
/// returned by [`crate::cache_new`]. The output must be aligned, disjoint from the
/// cache, and writable for [`ome_ps_A_singlet_result_len`] complex elements.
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
        matching_order_qcd > spacelike::MAX_MATCHING_ORDER,
        spacelike::A_singlet
    )
}

/// Number of complex elements required for a non-singlet tower through the given order.
/// Returns zero for an empty tower or an order above two.
#[unsafe(no_mangle)]
pub extern "C" fn ome_ps_A_non_singlet_result_len(matching_order_qcd: usize) -> usize {
    result_len_body!(
        matching_order_qcd > spacelike::MAX_MATCHING_ORDER,
        matching_order_qcd * 4
    )
}

/// Write the polarized non-singlet matching tower in row-major order, with shape
/// `(matching_order_qcd, 2, 2)`. The cache sets the Mellin moment, `nf` counts
/// light flavors below threshold, and `L` is the logarithm of the squared
/// factorization scale divided by the squared heavy-quark mass.
/// Null pointers and orders outside 1..=2 leave the buffer untouched.
///
/// # Safety
/// For a nonempty write, `cache` must be a live, exclusively accessible handle
/// returned by [`crate::cache_new`]. The output must be aligned, disjoint from the
/// cache, and writable for [`ome_ps_A_non_singlet_result_len`] complex elements.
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
        matching_order_qcd > spacelike::MAX_MATCHING_ORDER,
        spacelike::A_non_singlet
    )
}
