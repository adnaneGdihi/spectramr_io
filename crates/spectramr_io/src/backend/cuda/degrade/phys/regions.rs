//! The field ops' extra workspace ([`Ws`]) and the stages they share: host tables uploaded once
//! per call, the device smooth field ([`Ph::smooth`]) and the object support ([`Ph::support`]).

use super::{Io, PRB, Ph, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::degrade::draws::Src;
use crate::degrade::grid::unit_axis;

/// Floats of the host-table region per sample, past a fixed head for axes.
const TAB_PER_SAMPLE: usize = 256;
/// Modes of every smooth field the ops draw (`per_sample_rand(B, 4, 4)`).
pub(super) const MODES: usize = 4;

/// Byte offsets inside the op's extra region, each 256-byte aligned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ws {
    /// Host tables: draws, axes, small per-sample constants.
    pub tab: usize,
    pub tab_bytes: usize,
    /// The smooth field's float64 angle terms `[B][H + W][MODES]` of `(sin, cos)`.
    pub sm: usize,
    /// A float32 `B H W` field.
    pub field: usize,
    /// A second float32 field of `planes` planes (a ratio or gain, per coil when needed).
    pub field2: usize,
    /// The support's coil-maximum `|x|`, `B H W`.
    pub mag: usize,
    /// Per-sample scalars: peak bits `[B]`, extrema keys `[2 B]`, NaN flags `[B]`, means `[B]`,
    /// a second peak `[B]`.
    pub scal: usize,
    pub part: usize,
    /// An op's own bytes (`Ws::with_aux`).
    pub aux: usize,
    pub bytes: usize,
}

impl Ws {
    /// The regions for `shape`, the second field of `planes2` planes.
    pub fn new(shape: [usize; 4], planes2: usize) -> Ws {
        Self::with_aux(shape, planes2, 0)
    }

    /// [`Ws::new`] plus `aux_bytes` of the op's own.
    pub fn with_aux([b, _, h, w]: [usize; 4], planes2: usize, aux_bytes: usize) -> Ws {
        let hw = h * w;
        let mut at = 0usize;
        let mut take = |bytes: usize| {
            let o = at;
            at += bytes.div_ceil(256) * 256;
            o
        };
        let tab_bytes = 4 * (4 * (h + w) + 64 + b * TAB_PER_SAMPLE);
        Ws {
            tab: take(tab_bytes),
            tab_bytes,
            sm: take(16 * b * (h + w) * MODES),
            field: take(4 * b * hw),
            field2: take(4 * planes2 * hw),
            mag: take(4 * b * hw),
            scal: take(4 * 6 * b),
            part: take(16 * b * PRB),
            aux: take(aux_bytes),
            bytes: at,
        }
    }

    pub fn peak(&self) -> usize {
        self.scal
    }
    pub fn minmax(&self, b: usize) -> usize {
        self.scal + 4 * b
    }
    pub fn nan(&self, b: usize) -> usize {
        self.scal + 12 * b
    }
    pub fn mean(&self, b: usize) -> usize {
        self.scal + 16 * b
    }
    pub fn peak2(&self, b: usize) -> usize {
        self.scal + 20 * b
    }
}

/// Packs host tables into the table region, each 64-byte aligned, and uploads them in one copy.
pub(in super::super) struct Tables {
    buf: Vec<f32>,
}

impl Tables {
    pub fn new() -> Self {
        Tables { buf: Vec::new() }
    }

    /// Appends `v` and returns its float offset.
    pub fn push(&mut self, v: &[f32]) -> usize {
        let o = self.buf.len().next_multiple_of(16);
        self.buf.resize(o, 0.0);
        self.buf.extend_from_slice(v);
        o
    }

    /// Every sample's draws of `src` (`per` each), sample-major.
    pub fn draws(&mut self, src: &Src<'_>, b: usize) -> Result<usize> {
        Ok(self.push(&src.all(b)?))
    }

    /// Uploads into `ws.tab`; returns the device base address.
    pub fn upload(self, ph: &Ph, ws: &Ws) -> Result<u64> {
        if 4 * self.buf.len() > ws.tab_bytes {
            return Err(Error::Value(format!(
                "{} table floats exceed the {}-byte region",
                self.buf.len(),
                ws.tab_bytes
            )));
        }
        let at = ph.at(ws.tab);
        ph.dev.l.upload(at, &self.buf)?;
        Ok(at)
    }
}

impl Ph<'_> {
    /// Checks the extra region holds `ws`.
    pub fn check(&self, ws: &Ws) -> Result<()> {
        if self.dev.lay.extra_bytes < ws.bytes {
            return Err(Error::Value(format!(
                "field-op workspace region of {} bytes, the call needs {}",
                self.dev.lay.extra_bytes, ws.bytes
            )));
        }
        Ok(())
    }

    /// `smooth::smooth_field` of every sample into `dst` (`B H W`, unit peak, float32 order of the
    /// host): `uni` the device address of the `4 MODES` uniforms per sample, `axes` that of
    /// `unit_axis(h)` then `unit_axis(w)`.
    pub fn smooth(&self, ws: &Ws, uni: u64, axes: u64, max_cycles: f32, f: u64) -> Result<()> {
        let [b, _, h, w] = self.dev.shape;
        let (sm, pk) = (self.at(ws.sm), self.at(ws.peak2(b)));
        let ys = axes;
        let xs = axes + 4 * h as u64;
        let mut a = [
            Arg::P(uni),
            u(b),
            u(MODES),
            u(h),
            u(w),
            Arg::F(max_cycles),
            Arg::P(ys),
            Arg::P(xs),
            Arg::P(sm),
        ];
        self.run("ph_sm_tab", b * (h + w) * MODES, &mut a)?;
        self.dev.l.zero(pk, 4 * b)?;
        let mut a = [
            Arg::P(sm),
            u(b),
            u(MODES),
            u(h),
            u(w),
            Arg::P(f),
            Arg::P(pk),
        ];
        self.run("ph_sm_field", b * h * w, &mut a)?;
        self.over_peak(b, h * w, (f, pk), f32::MIN_POSITIVE)
    }

    /// Each of the `n` fields of `size` values over its peak, floored at `floor`.
    pub fn over_peak(
        &self,
        n: usize,
        size: usize,
        (field, peak): (u64, u64),
        floor: f32,
    ) -> Result<()> {
        let mut a = [
            Arg::P(field),
            Arg::P(peak),
            u(n),
            Arg::L(size as u64),
            Arg::F(floor),
        ];
        self.run("ph_div_peak", n * size, &mut a)
    }

    /// The support's coil-maximum `|x|` into `ws.mag` and its peak bits into `ws.peak()`.
    pub fn support(&self, ws: &Ws, io: Io) -> Result<()> {
        let [b, c, h, w] = self.dev.shape;
        let pk = self.at(ws.peak());
        self.dev.l.zero(pk, 4 * b)?;
        let mut a = [
            Arg::P(io.x),
            Arg::U(io.real.into()),
            u(b),
            u(c),
            Arg::L((h * w) as u64),
            Arg::P(self.at(ws.mag)),
            Arg::P(pk),
        ];
        self.run("ph_supmag", b * h * w, &mut a)
    }
}

/// `unit_axis(h)` then `unit_axis(w)`.
pub(super) fn unit_axes(h: usize, w: usize) -> Vec<f32> {
    let mut a = unit_axis(h);
    a.extend(unit_axis(w));
    a
}
