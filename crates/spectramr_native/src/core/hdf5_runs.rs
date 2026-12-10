//! Box copies of the HDF5 reader: the C-order contiguous runs of a box placed in two arrays, and
//! the byte copy of those runs. A run is the box suffix that is contiguous in both arrays; runs
//! come a [`Row`] at a time (the next axis out), so a short run (one 8-byte element of an M4Raw
//! column chunk) is a fixed-size move in a loop rather than one `memmove` call each. Bytes moved
//! and their order are the per-run walk's (`hdf5_runs_tests`).

use super::hdf5::Result;

pub(super) fn strides(shape: &[u64]) -> Vec<u64> {
    let mut s = vec![1u64; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * shape[k + 1];
    }
    s
}

/// The first axis that is part of the innermost contiguous run of box `ext` in both arrays.
pub(super) fn run_axis(ss: &[u64], ds: &[u64], ext: &[u64]) -> usize {
    let mut d = ext.len().saturating_sub(1);
    while d > 0 && ext[d] == ss[d] && ext[d] == ds[d] {
        d -= 1;
    }
    d
}

/// One row of runs: `rows` runs of `len` elements, the first at `(s, t)`, each next one
/// `s_step`/`t_step` elements on (the axis just outside the run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Row {
    pub s: u64,
    pub t: u64,
    pub len: u64,
    pub rows: u64,
    pub s_step: u64,
    pub t_step: u64,
}

/// Calls `f` for each [`Row`] of contiguous runs of the box `ext` placed at `so` in an array of
/// shape `ss` and at `dof` in one of shape `ds`, in the C order of the runs.
pub(super) fn rows(
    ss: &[u64],
    so: &[u64],
    ds: &[u64],
    dof: &[u64],
    ext: &[u64],
    mut f: impl FnMut(Row) -> Result<()>,
) -> Result<()> {
    let one = |s, t, len| Row {
        s,
        t,
        len,
        rows: 1,
        s_step: 0,
        t_step: 0,
    };
    if ext.is_empty() {
        return f(one(0, 0, 1));
    }
    if ext.contains(&0) {
        return Ok(());
    }
    let (sst, dst) = (strides(ss), strides(ds));
    let d = run_axis(ss, ds, ext);
    let len: u64 = ext[d..].iter().product();
    if d == 0 {
        return f(one(so[0] * sst[0], dof[0] * dst[0], len));
    }
    // The row axis `d - 1` is walked by the callee; the index runs over the axes before it.
    let r = d - 1;
    let mut idx = vec![0u64; r];
    loop {
        let (mut s, mut t) = (
            so[d] * sst[d] + so[r] * sst[r],
            dof[d] * dst[d] + dof[r] * dst[r],
        );
        for k in 0..r {
            s += (so[k] + idx[k]) * sst[k];
            t += (dof[k] + idx[k]) * dst[k];
        }
        f(Row {
            s,
            t,
            len,
            rows: ext[r],
            s_step: sst[r],
            t_step: dst[r],
        })?;
        let mut k = r;
        loop {
            if k == 0 {
                return Ok(());
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < ext[k] {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// Calls `f(src_elem, dst_elem, len)` for each contiguous run, in C order (see [`rows`]).
pub(super) fn runs(
    ss: &[u64],
    so: &[u64],
    ds: &[u64],
    dof: &[u64],
    ext: &[u64],
    mut f: impl FnMut(u64, u64, u64) -> Result<()>,
) -> Result<()> {
    rows(ss, so, ds, dof, ext, |w| {
        (0..w.rows).try_for_each(|i| f(w.s + i * w.s_step, w.t + i * w.t_step, w.len))
    })
}

/// `L`-byte runs of one [`Row`] in bytes: a fixed-size move each, where a run-length copy calls
/// `memmove` per run (a column chunk of M4Raw is 8-byte runs).
#[inline(always)]
fn copy_fixed<const L: usize>(src: &[u8], dst: &mut [u8], w: [usize; 5]) {
    let [s, t, rows, ss, ts] = w;
    for i in 0..rows {
        let (a, b) = (s + i * ss, t + i * ts);
        dst[b..b + L].copy_from_slice(&src[a..a + L]);
    }
}

/// Copies the box `ext` of `src` (shape `ss`, at `so`) into `dst` (shape `ds`, at `dof`);
/// elements of `es` bytes. Bytes moved are exactly the runs of [`runs`].
pub(super) fn copy_box(
    src: &[u8],
    dst: &mut [u8],
    es: usize,
    (ss, so): (&[u64], &[u64]),
    (ds, dof): (&[u64], &[u64]),
    ext: &[u64],
) -> Result<()> {
    rows(ss, so, ds, dof, ext, |w| {
        let lb = w.len as usize * es;
        let at = [w.s, w.t, w.rows, w.s_step, w.t_step].map(|x| x as usize);
        let p = [at[0] * es, at[1] * es, at[2], at[3] * es, at[4] * es];
        match lb {
            1 => copy_fixed::<1>(src, dst, p),
            2 => copy_fixed::<2>(src, dst, p),
            4 => copy_fixed::<4>(src, dst, p),
            8 => copy_fixed::<8>(src, dst, p),
            16 => copy_fixed::<16>(src, dst, p),
            _ => {
                for i in 0..p[2] {
                    let (a, b) = (p[0] + i * p[3], p[1] + i * p[4]);
                    dst[b..b + lb].copy_from_slice(&src[a..a + lb]);
                }
            }
        }
        Ok(())
    })
}
