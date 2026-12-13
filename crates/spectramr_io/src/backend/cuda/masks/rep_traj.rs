//! The trajectory patterns (`radial`/`golden_angle`, `spiral`) of the 2-D repetition pair
//! (`rep_traj.cu`): the golden ordering of `backend::cuda::traj`, rotated by the stream's drawn
//! offset and ranked on the grid, bitwise `rep_draw::Draw::grid`. Each phase is one launch over
//! every slot; an independent second draw repeats first/pick with the `m2` stream.

use super::rep2d::{Pair, Pattern};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::traj::{Geometry, Request};
use crate::core::error::{Error, Result};
use crate::masks::traj::{
    REP_SPIRAL_PER_ARM, REP_SPIRAL_TURNS, golden_step_f32, spiral_arms, spiral_golden_step,
};

const BLOCK: u32 = 32;
const SAMPLE_BLOCK: u32 = 256;
const MAX_GRID_Y: usize = 65_535;

/// The ordering of `golden_radial_ordering` / `golden_spiral_ordering` and its quantum.
fn ordering(pattern: Pattern, h: usize, w: usize) -> (Request, usize) {
    match pattern {
        Pattern::Spiral => (
            Request::Spiral {
                arms: spiral_arms(h, w, REP_SPIRAL_PER_ARM),
                turns: REP_SPIRAL_TURNS,
                per: REP_SPIRAL_PER_ARM,
                golden: true,
            },
            1,
        ),
        _ => (
            Request::Radial {
                per: h.max(w),
                spokes: 4 * h.max(w),
                golden: true,
            },
            h.max(w),
        ),
    }
}

/// [`super::rep2d::draw`] for a trajectory pattern; the scratch is `scratch_words_for` words a slot.
pub(super) fn draw(
    l: &Launch,
    (flags, keys): (u64, u64),
    (m1, m2, ach, status, scratch): (u64, u64, u64, u64, u64),
    p: &Pair,
    w: usize,
) -> Result<()> {
    let (b, s, h) = p.dims;
    let [r0, r1, c0, c1] = p.window;
    let slots = b * s;
    let (req, quantum) = ordering(p.pattern, h, w);
    let g = req.geometry()?;
    let Geometry { n, .. } = g;
    if h * w >= 1 << 31 || n >= 1 << 31 {
        return Err(Error::Value(format!(
            "device repetition masks of {h}x{w} with {n} samples"
        )));
    }
    let slot_blocks = slots.div_ceil(BLOCK as usize) as u32;
    let mut a = [
        Arg::P(flags),
        Arg::P(ach),
        Arg::P(status),
        Arg::P(scratch),
        u(b),
        u(s),
        u(h),
        u(w),
        Arg::D(p.acceleration),
        u(r0),
        u(r1),
        u(c0),
        u(c1),
    ];
    l.run("r2t_prep", (slot_blocks, 1), BLOCK, &mut a)?;
    let draws: usize = if p.mode == 0 { 2 } else { 1 };
    for which in 0..draws {
        let mut a = [
            Arg::P(status),
            Arg::P(scratch),
            u(b),
            u(s),
            u(h * w),
            Arg::L(n as u64),
        ];
        let init_blocks = (slots * h * w).div_ceil(SAMPLE_BLOCK as usize) as u32;
        l.run("r2t_init", (init_blocks, 1), SAMPLE_BLOCK, &mut a)?;
        let mut a = vec![
            Arg::P(keys),
            Arg::P(status),
            Arg::P(scratch),
            u(b),
            u(s),
            u(h),
            u(w),
            u(which),
            Arg::U(g.kind),
            Arg::L(g.per as u64),
            Arg::L(g.lines as u64),
            Arg::L(n as u64),
            Arg::F(golden_step_f32()),
            Arg::D(spiral_golden_step()),
            Arg::F(g.turns),
            Arg::F(g.shape.tt),
            Arg::F(g.shape.half),
            Arg::F(g.shape.lin),
            Arg::F(g.shape.one_m),
        ];
        let grid = (
            n.div_ceil(SAMPLE_BLOCK as usize) as u32,
            slots.min(MAX_GRID_Y) as u32,
        );
        l.run("r2t_first", grid, SAMPLE_BLOCK, &mut a)?;
        let mut a = [
            Arg::P(m1),
            Arg::P(m2),
            Arg::P(ach),
            Arg::P(status),
            Arg::P(scratch),
            u(b),
            u(s),
            u(h),
            u(w),
            Arg::D(p.acceleration),
            Arg::L(n as u64),
            Arg::L(quantum as u64),
            u(which),
        ];
        l.run("r2t_pick", (slot_blocks, 1), BLOCK, &mut a)?;
    }
    let mut a = [
        Arg::P(keys),
        Arg::P(status),
        Arg::P(m1),
        Arg::P(m2),
        Arg::P(scratch),
        u(b),
        u(s),
        u(h * w),
        Arg::D(p.acceleration),
        u(p.mode as usize),
    ];
    l.run("r2t_finish", (slot_blocks, 1), BLOCK, &mut a)
}
