//! The shift of one repetition against the first on the device: the cross-power over the window,
//! the coarse cuFFT peak and the sub-pixel matrix-DFT peak (`kernels::repetition::register`).

use super::{Layout, REGION, UPSAMPLE};
use crate::backend::cuda::runtime::common::{blocks_1d, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;

pub(super) fn grid(total: usize) -> Result<(u32, u32)> {
    Ok((blocks_1d(total as u64, 256, 1 << 20), 1))
}

/// The workspace and where its parts sit.
pub(super) struct Ws {
    pub base: u64,
    pub bytes: usize,
    pub y: Layout,
}

impl Ws {
    pub fn at(&self, o: usize) -> Arg {
        Arg::P(self.base + o as u64)
    }
    pub fn addr(&self, o: usize) -> u64 {
        self.base + o as u64
    }
}

/// The shift of repetition `j` against the first, left in the workspace's shift table.
pub(super) fn estimate(
    (l, device): (&Launch, i32),
    ws: &Ws,
    shape: [usize; 4],
    (start, len): (usize, usize),
    (anchor, rep): (u64, u64),
    j: usize,
) -> Result<()> {
    let [_, c, h, w] = shape;
    let (y, slice) = (&ws.y, c * h * w);
    let off = (start * slice * 8) as u64;
    let mut a = [
        Arg::P(anchor + off),
        Arg::P(rep + off),
        ws.at(y.cross),
        u(len),
        Arg::L(slice as u64),
    ];
    l.run("nx_cross", grid(slice)?, 256, &mut a)?;
    let mut a = [ws.at(y.cross), ws.at(y.buf), u(c), u(h), u(w)];
    l.run("nx_prep", grid(slice)?, 256, &mut a)?;
    let fft = (ws.addr(y.fft), ws.bytes - y.fft);
    let buf = ws.addr(y.buf);
    plan::fft2(l, device, (h, w), c, buf, buf, fft, true)?;
    let scale = Arg::F(1.0 / ((h * w) as f32).sqrt());
    let mut a = [ws.at(y.buf), ws.at(y.surf), u(c), u(h), u(w), scale];
    l.run("nx_surface", grid(h * w)?, 256, &mut a)?;
    let mut a = [ws.at(y.surf), u(h * w), ws.at(y.peaks), u(0)];
    l.run("nx_argmax_f32", (1, 1), 256, &mut a)?;
    for (axis, n, table) in [(0usize, h, y.ty), (1, w, y.tx)] {
        let mut a = [
            ws.at(y.peaks),
            ws.at(table),
            u(h),
            u(w),
            u(REGION),
            u(UPSAMPLE),
            u(axis),
        ];
        l.run("nx_table", grid(REGION * n)?, 256, &mut a)?;
    }
    let mut a = [
        ws.at(y.cross),
        ws.at(y.ty),
        ws.at(y.t1),
        u(c),
        u(h),
        u(w),
        u(REGION),
    ];
    l.run("nx_mixrows", grid(c * REGION * w)?, 256, &mut a)?;
    let mut a = [ws.at(y.t1), ws.at(y.tx), ws.at(y.t2), u(c), u(w), u(REGION)];
    l.run("nx_mixcols", grid(c * REGION * REGION)?, 256, &mut a)?;
    let mut a = [ws.at(y.t2), ws.at(y.fine), u(c), u(REGION)];
    l.run("nx_fine", grid(REGION * REGION)?, 256, &mut a)?;
    let mut a = [ws.at(y.fine), u(REGION * REGION), ws.at(y.peaks), u(1)];
    l.run("nx_argmax_f64", (1, 1), 256, &mut a)?;
    let mut a = [
        ws.at(y.peaks),
        ws.at(y.shifts),
        u(j),
        u(h),
        u(w),
        u(REGION),
        u(UPSAMPLE),
    ];
    l.run("nx_commit", (1, 1), 1, &mut a)
}
