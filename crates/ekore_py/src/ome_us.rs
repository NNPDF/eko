//! The unpolarized, space-like |OME|.
#![allow(non_snake_case)]

use ekore::operator_matrix_elements::unpolarized::spacelike;
use numpy::{Complex64, PyArray1, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

use crate::cache::Cache;

ome_matrix_binding!(spacelike::A_singlet, dim = 3, max_order = 2, "singlet");
ome_matrix_binding!(
    spacelike::A_non_singlet,
    dim = 2,
    max_order = 2,
    "non-singlet"
);

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(A_singlet, m)?)?;
    m.add_function(wrap_pyfunction!(A_non_singlet, m)?)?;
    Ok(())
}
