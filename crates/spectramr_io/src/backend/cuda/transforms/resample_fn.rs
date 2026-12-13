//! `resample_into` of `(C, X, Y, Z)` tensors already on the device, as a function call: the
//! `Resample` stage's kernels (`rs_lines`, `rs_sample`, the B-spline prefilter) through the shared
//! `sample`, over the caller's buffers and stream, with the host's grid maps (`row`). One grid
//! serves every channel, so a batch folds into `C`. The identity map is all the kernels have, so
//! an affine chain or a default other than +0 raises by name instead of being dropped.
//! Workspace (256-aligned): the 33-double row, the scanline ends, the B-spline coefficients.

use super::lanec;
use super::resample::sample;
use crate::backend::cuda::runtime::common::aligned;
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::kernels::interp::{Grid, Interp, interp_of};
use crate::transforms::device::resample::{RS_ROW, pixel_tag, row};

/// One validated call.
pub struct Plan {
    kernel: &'static str,
    mode: usize,
    elem: usize,
    channels: usize,
    src: [usize; 3],
    dst: [usize; 3],
    rows: Vec<f64>,
}

fn dims(g: &Grid, what: &str) -> Result<usize> {
    if g.is_empty() {
        return Err(Error::Unsupported(format!(
            "resample:grid on the device takes non-empty grids, {what} is {:?}",
            g.size
        )));
    }
    g.len()
        .ok_or_else(|| Error::Value(format!("{what} {:?} overflows", g.size)))
}

impl Plan {
    /// `x_shape` and `out_shape` are the tensors' `(C, X, Y, Z)`; they must match the grids.
    pub fn new(
        (x_shape, out_shape): ([usize; 4], [usize; 4]),
        (src, dst): (&Grid, &Grid),
        interpolation: &str,
        dtype: DType,
        (default, chain): (f64, usize),
    ) -> Result<Plan> {
        if chain > 0 {
            return Err(Error::Unsupported(
                "resample:grid on the device resamples through the identity map; an affine \
                 chain has no CUDA kernel"
                    .into(),
            ));
        }
        if default.to_bits() != 0 {
            return Err(Error::Unsupported(format!(
                "resample:grid on the device fills outside the input with +0, not {default}"
            )));
        }
        let kernel = pixel_tag(dtype)?;
        let mode = match interp_of(interpolation)? {
            Interp::Nearest => 0,
            Interp::Linear => 1,
            Interp::BSpline => 2,
        };
        let (vin, vout) = (dims(src, "src_grid")?, dims(dst, "dst_grid")?);
        let want = |g: &Grid| [x_shape[0], g.size[0], g.size[1], g.size[2]];
        if x_shape != want(src) || out_shape != want(dst) {
            return Err(Error::Value(format!(
                "x {x_shape:?} and out {out_shape:?} must be (C, *src size {:?}) and \
                 (C, *dst size {:?})",
                src.size, dst.size
            )));
        }
        let c = x_shape[0];
        if c == 0 || c.checked_mul(vin).is_none() || c.checked_mul(vout).is_none() {
            return Err(Error::Value(format!("{c} channels of {vin} voxels")));
        }
        let mut rows = Vec::with_capacity(RS_ROW);
        row(&mut rows, &dst.maps()?, &src.maps()?, [0, 0, 0]);
        Ok(Plan {
            kernel,
            mode,
            elem: dtype.size(),
            channels: c,
            src: src.size,
            dst: dst.size,
            rows,
        })
    }

    pub fn in_bytes(&self) -> usize {
        self.elem * self.channels * self.src.iter().product::<usize>()
    }

    pub fn out_bytes(&self) -> usize {
        self.elem * self.channels * self.dst.iter().product::<usize>()
    }

    /// Offsets of the row, the scanline ends and the coefficients, and the bytes after them.
    fn layout(&self) -> [usize; 4] {
        let lines = aligned(48 * self.dst[1] * self.dst[2]);
        let coef = if self.mode == 2 {
            aligned(8 * self.in_bytes() / self.elem)
        } else {
            0
        };
        let at = aligned(8 * RS_ROW);
        [0, at, at + lines, at + lines + coef]
    }

    /// Workspace bytes to allocate: the layout plus the slack that aligns an unaligned base.
    pub fn workspace(&self) -> usize {
        self.layout()[3] + 256
    }

    /// The buffers' addresses and sizes against the plan; returns the aligned workspace base.
    pub fn check(&self, (x, out): (u64, u64), (ws, ws_bytes): (u64, usize)) -> Result<u64> {
        let e = self.elem as u64;
        if !x.is_multiple_of(e) || !out.is_multiple_of(e) {
            return Err(Error::Value(format!(
                "resample:grid buffers must be {e}-byte aligned, got {x:#x} and {out:#x}"
            )));
        }
        let (xe, oe) = (x + self.in_bytes() as u64, out + self.out_bytes() as u64);
        if x < oe && out < xe {
            return Err(Error::Value(
                "resample:grid writes out while it reads x; the buffers overlap".into(),
            ));
        }
        let base = ws.next_multiple_of(256);
        let have = ws_bytes.saturating_sub((base - ws) as usize);
        if have < self.layout()[3] {
            return Err(Error::Value(format!(
                "resample:grid workspace holds {have} usable bytes, the call needs {}",
                self.layout()[3]
            )));
        }
        Ok(base)
    }
}

/// Enqueue the resampling of the tensor at `x` into `out` on `stream` of `device`.
pub fn grid_into(
    plan: &Plan,
    (device, stream): (i32, u64),
    (x, out): (u64, u64),
    ws: (u64, usize),
) -> Result<()> {
    let base = plan.check((x, out), ws)?;
    let [rows, lines, coef, _] = plan.layout().map(|o| base + o as u64);
    let c0 = Launch::new(&lanec::MODULE, device, stream)?;
    c0.upload(rows, &plan.rows)?;
    let [nx, ny, nz] = plan.src;
    let shape = [1, plan.channels, nx, ny, nz];
    let vol = plan.dst.iter().product();
    let n = [plan.dst[1] * plan.dst[2], vol];
    sample(
        (&c0, plan.kernel),
        plan.mode,
        (x, out, coef),
        (rows, lines),
        shape,
        n,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(size: [usize; 3]) -> Grid {
        Grid {
            size,
            origin: [0.0; 3],
            spacing: [1.0; 3],
            direction: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    fn plan(c: usize, s: [usize; 3], d: [usize; 3], interp: &str, t: DType) -> Result<Plan> {
        let (a, b) = (grid(s), grid(d));
        let shapes = ([c, s[0], s[1], s[2]], [c, d[0], d[1], d[2]]);
        Plan::new(shapes, (&a, &b), interp, t, (0.0, 0))
    }

    #[test]
    fn sizes_follow_the_grids_and_the_mode() {
        let p = plan(3, [4, 5, 6], [2, 3, 7], "linear", DType::F32).unwrap();
        assert_eq!((p.in_bytes(), p.out_bytes()), (4 * 3 * 120, 4 * 3 * 42));
        assert_eq!(p.layout(), [0, 512, 512 + 1024, 512 + 1024]);
        let b = plan(3, [4, 5, 6], [2, 3, 7], "bspline", DType::F64).unwrap();
        assert_eq!(b.layout()[3] - b.layout()[2], aligned(8 * 360));
        assert_eq!(b.workspace(), b.layout()[3] + 256);
    }

    #[test]
    fn a_wrong_axis_order_or_channel_count_is_refused() {
        let (a, b) = (grid([4, 5, 6]), grid([2, 3, 7]));
        let new = |x: [usize; 4], o: [usize; 4]| {
            Plan::new((x, o), (&a, &b), "linear", DType::F32, (0.0, 0))
        };
        assert!(new([1, 4, 5, 6], [1, 2, 3, 7]).is_ok());
        assert!(new([1, 5, 4, 6], [1, 2, 3, 7]).is_err());
        assert!(new([1, 4, 5, 6], [1, 3, 2, 7]).is_err());
        assert!(new([1, 4, 5, 6], [2, 2, 3, 7]).is_err());
    }

    #[test]
    fn what_the_kernels_cannot_do_raises_by_name() {
        let (a, b) = (grid([4, 4, 4]), grid([4, 4, 4]));
        let s = ([1, 4, 4, 4], [1, 4, 4, 4]);
        let new = |i: &str, t: DType, d: (f64, usize)| Plan::new(s, (&a, &b), i, t, d);
        let msg = |r: Result<Plan>| format!("{}", r.err().unwrap());
        assert!(msg(new("linear", DType::F32, (0.0, 1))).contains("affine chain"));
        assert!(msg(new("linear", DType::F32, (1.5, 0))).contains("+0"));
        assert!(msg(new("linear", DType::F32, (-0.0, 0))).contains("+0"));
        assert!(msg(new("lanczos", DType::F32, (0.0, 0))).contains("lanczos"));
        assert!(msg(new("linear", DType::U16, (0.0, 0))).contains("uint16"));
        let empty = grid([4, 0, 4]);
        let r = Plan::new(
            ([1, 4, 0, 4], s.1),
            (&empty, &b),
            "linear",
            DType::F32,
            (0.0, 0),
        );
        assert!(msg(r).contains("non-empty"));
    }

    #[test]
    fn buffers_must_be_aligned_disjoint_and_the_workspace_big_enough() {
        let p = plan(1, [4, 4, 4], [4, 4, 4], "nearest", DType::F32).unwrap();
        let need = p.workspace();
        let ws = (4096 + 8, need - 256);
        assert_eq!(p.check((1 << 20, 2 << 20), (4096, need)).unwrap(), 4096);
        assert!(p.check((1 << 20, 2 << 20), ws).is_err());
        assert!(p.check((1 << 20, (1 << 20) + 4), (4096, need)).is_err());
        assert!(p.check(((1 << 20) + 2, 2 << 20), (4096, need)).is_err());
        let base = p.check((1 << 20, 2 << 20), (4096 + 8, need + 256)).unwrap();
        assert_eq!(base, 4352);
        assert!(p.check((1 << 20, 2 << 20), (4096, need - 257)).is_err());
    }
}
