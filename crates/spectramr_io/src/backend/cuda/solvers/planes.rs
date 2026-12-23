//! The launches of `mri.cu` and the thresholds, shared by [`super::space`]'s operations.

use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, coef, lead, same, u};
use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::solvers::space::{Coef, Coils, Corner, Lead, scratch_holds};

type S<'a> = Coef<'a, DevScalars>;

impl CudaSpace {
    pub(super) fn weights_of(&self, len: usize) -> Result<DevWeights> {
        Ok(DevWeights {
            ptr: self.take(4 * len)?,
            len,
            gram: None,
        })
    }

    pub(super) fn shrink(
        &self,
        (t, clip): (S, bool),
        (h, w): (usize, usize),
        corner: Corner,
        x: &DevVector,
    ) -> Result<()> {
        same("planes", x.len % (h * w).max(1), 0)?;
        let n = self.per_item(x.len)?;
        let [s, k] = coef(t);
        let mut a = [
            s,
            k,
            Arg::P(x.ptr),
            u(h),
            u(w),
            u(corner.0),
            u(corner.1),
            Arg::U(clip.into()),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run("sv_shrink", (n, self.items), &mut a)
    }

    pub(super) fn weigh_by(
        &self,
        c: &Coils,
        w: (&DevWeights, Lead),
        s: f32,
        y: &DevVector,
    ) -> Result<()> {
        let hw = c.grid.plane();
        same("weights", w.0.len, w.1.items * w.1.frames * hw)?;
        same("coil data", y.len, self.items * c.data())?;
        let planes = self.items * c.grid.frames * c.coils;
        let [li, lf] = lead(w.1);
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(w.0.ptr),
            Arg::F(s),
            Arg::L(hw as u64),
            u(c.coils),
            u(c.grid.frames),
            li,
            lf,
            u(planes),
        ];
        self.run("sv_weigh", (hw, planes), &mut a)
    }

    /// `sv_expand` or `sv_combine` over `planes` planes.
    pub(super) fn coils(
        &self,
        name: &str,
        c: &Coils,
        (maps, from, to): (&DevVector, u64, u64),
        planes: usize,
    ) -> Result<()> {
        let hw = c.grid.plane();
        same("coil maps", maps.len, c.maps_len())?;
        let [li, lf] = lead(c.maps);
        let mut a = [
            Arg::P(maps.ptr),
            Arg::P(from),
            Arg::P(to),
            Arg::L(hw as u64),
            u(c.coils),
            u(c.sets),
            u(c.grid.frames),
            li,
            lf,
            u(planes),
        ];
        self.run(name, (hw, planes), &mut a)
    }

    pub(super) fn shift(
        &self,
        (h, w): (usize, usize),
        (sh, sw): (usize, usize),
        (src, dst, s): (u64, u64, f32),
        planes: usize,
    ) -> Result<()> {
        let mut a = [
            Arg::P(src),
            Arg::P(dst),
            u(h),
            u(w),
            u(sh),
            u(sw),
            Arg::F(s),
            u(planes),
        ];
        self.run("sv_shift", (h * w, planes), &mut a)
    }

    /// `fft2c` in place through `tmp`.
    pub(super) fn centred(
        &self,
        (h, w): (usize, usize),
        inverse: bool,
        x: &DevVector,
        tmp: &DevVector,
    ) -> Result<()> {
        scratch_holds(tmp.len, x.len)?;
        same("planes", x.len % (h * w).max(1), 0)?;
        let planes = x.len / (h * w).max(1);
        let scale = (1.0 / ((h * w) as f64).sqrt()) as f32;
        self.shift((h, w), (h / 2, w / 2), (x.ptr, tmp.ptr, 1.0), planes)?;
        self.dft((h, w), planes, tmp.ptr, inverse)?;
        let back = (h.div_ceil(2), w.div_ceil(2));
        self.shift((h, w), back, (tmp.ptr, x.ptr, scale), planes)
    }

    /// Every wavelet level of `x`, through `tmp` and back.
    pub(super) fn levels(
        &self,
        bank: &Bank,
        taps: &DevWeights,
        ((h, w), inverse): ((usize, usize), bool),
        (x, tmp): (&DevVector, &DevVector),
    ) -> Result<()> {
        bank.coarse(h, w)?;
        same("taps", taps.len, 2 * bank.len())?;
        same("wavelet", x.len, tmp.len)?;
        same("planes", x.len % (h * w), 0)?;
        let name = match bank.len() {
            2 => "sv_dwt2",
            8 => "sv_dwt8",
            _ => "sv_dwt",
        };
        let planes = x.len / (h * w);
        for l in 0..bank.levels {
            let l = if inverse { bank.levels - 1 - l } else { l };
            let (rows, cols) = (h >> l, w >> l);
            for (src, dst, down) in [(x.ptr, tmp.ptr, !inverse), (tmp.ptr, x.ptr, inverse)] {
                let mut a = [
                    Arg::P(src),
                    Arg::P(dst),
                    Arg::P(taps.ptr),
                    u(bank.len()),
                    Arg::L((h * w) as u64),
                    u(w),
                    u(rows),
                    u(cols),
                    Arg::U(down.into()),
                    Arg::U(inverse.into()),
                    u(planes),
                ];
                self.run(name, (rows * cols, planes), &mut a)?;
            }
        }
        Ok(())
    }
}
