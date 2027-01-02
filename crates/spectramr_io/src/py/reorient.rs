//! Python shims of `core/reorient.rs`: `as_closest_canonical` as data movement on a tensor. The
//! orientation is computed once on the host from the affine (`reorient_plan`); the data then moves
//! on the tensor's device, `reorient_cpu` here and `gpu_reorient` (`reorient_cuda.rs`). The
//! buffers are byte views torch or numpy own, so every dtype goes through the same two calls.

use super::core::reorient::{self, Gather};
use super::core::{orientation, scoped_par};
use super::header::{affine_arg, affine_out};
use super::plane::err;
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::prelude::*;

/// `(perm, flips, affine)` of `as_closest_canonical` for a volume of spatial `shape`: the output
/// axis `d` is input axis `perm[d]`, input axis `a` is flipped when `flips[a]`; the identity and
/// the given affine when it is already RAS+.
#[pyfunction]
fn reorient_plan<'py>(
    py: Python<'py>,
    affine: &Bound<'py, PyAny>,
    shape: [usize; 3],
) -> PyResult<(Vec<usize>, Vec<bool>, Bound<'py, PyAny>)> {
    let aff = affine_arg("affine", affine)?;
    Ok(match orientation::canonical(&aff, shape).map_err(err)? {
        Some(c) => (
            c.perm.to_vec(),
            c.flips.to_vec(),
            affine_out(py, &c.affine)?,
        ),
        None => (vec![0, 1, 2], vec![false; 3], affine_out(py, &aff)?),
    })
}

/// `dst` = the `(lead, *shape)` volumes of `src` flipped and transposed (`reorient_plan`'s
/// `flips` then `perm`), both as the bytes of `elem`-byte elements.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src, dst, elem, lead, shape, perm, flips, threads=None))]
fn reorient_cpu(
    py: Python<'_>,
    src: PyReadonlyArray1<'_, u8>,
    mut dst: PyReadwriteArray1<'_, u8>,
    elem: usize,
    lead: usize,
    shape: [usize; 3],
    perm: [usize; 3],
    flips: [bool; 3],
    threads: Option<usize>,
) -> PyResult<()> {
    let g = Gather::new(lead, shape, perm, flips).map_err(err)?;
    let threads = match threads {
        Some(n) => n,
        None => scoped_par::threads().map_err(|e| err(e.into()))?,
    };
    let (s, d) = (
        super::c_slice("src", &src)?,
        super::c_slice_mut("dst", &mut dst)?,
    );
    py.detach(|| reorient::reorient_into(&g, elem, s, d, threads))
        .map_err(err)
}

/// The backends this build runs the op on, in preference order of the tensor's device.
#[pyfunction]
fn reorient_backends() -> Vec<&'static str> {
    let mut b = vec!["cpu"];
    if cfg!(feature = "cuda") {
        b.push("cuda");
    }
    b
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reorient_plan, m)?)?;
    m.add_function(wrap_pyfunction!(reorient_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(reorient_backends, m)?)?;
    #[cfg(feature = "cuda")]
    super::reorient_cuda::register(m)?;
    Ok(())
}
