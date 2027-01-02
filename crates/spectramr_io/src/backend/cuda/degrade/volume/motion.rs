//! The motion axes on device batches (`degrade::volume::motion`, whose plan this runs): per pose
//! one render, one forward cuFFT over the encoded axes and the pick of the pose's lines times
//! their phase, then one inverse cuFFT. The FFT shifts are folded into the render's and the
//! pick's indexing. The host skips readout transforms that cancel; here every pose takes the full
//! transform, so the two agree to FFT rounding.

use super::{Vd, bits, noise};
use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::degrade::kspace::centred_freqs;
use crate::degrade::volume::motion::MotionPlan;
use crate::degrade::volume::motion::render::pulse_norm;
use crate::kernels::math::axis::linspace_f32;

pub(crate) static MOTION: Module = Module {
    name: "volume_motion.cu",
    source: concat!(
        include_str!("../../runtime/rng.cu"),
        include_str!("../../runtime/fconst.cuh"),
        include_str!("../../runtime/powpos.cu"),
        include_str!("../../runtime/sincos.cu"),
        include_str!("../../runtime/cplx.cuh"),
        include_str!("../../runtime/interp.cuh"),
        include_str!("../volume_motion.cu"),
    ),
    kernels: &["vm_render", "vm_pick"],
};

/// `Form` of a pose that is the image itself.
const IMAGE: u32 = 5;

/// The plan's tables in upload order: the line poses, `linspace`, the axis values and numbers of
/// the poses, the frequencies and the shifts.
pub(super) fn tables(p: &MotionPlan, size: [usize; 3]) -> Vec<Vec<u32>> {
    let each = |f: fn(usize) -> Vec<f32>| bits(&size.into_iter().flat_map(f).collect::<Vec<_>>());
    let mut t = vec![Vec::new(); 6];
    if let Some(p) = &p.poses {
        t[0] = p.lines.iter().map(|&l| l as u32).collect();
        t[1] = each(|n| linspace_f32(-1.0, 1.0, n));
        t[2] = bits(&p.render.axes);
        t[3] = bits(&p.render.q);
    }
    if let Some(p) = &p.phase {
        t[4] = each(centred_freqs);
        t[5] = bits(&p.d.concat());
    }
    t
}

pub(super) fn run(vd: &Vd, p: &MotionPlan, volume: bool, (x, out): (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let (n, t) = (vd.n(), &vd.tabs);
    let l = Launch::new(&MOTION, vd.ordinal, vd.stream)?;
    let blocks = grid_checked(n)?;
    let (dims, batch) = noise::grid(vd.shape, volume);
    let (tmp, work) = (vd.at(vd.r.tmp), (vd.at(vd.r.fft.0), vd.r.fft.1));
    let fft = |io: (u64, u64), inverse: bool| {
        plan::fftn(&vd.l, vd.ordinal, &dims, batch, io, work, inverse)
    };
    let shift_d = Arg::U(volume.into());
    let (moving, samples, first) = p.phase.as_ref().map_or((0, 1, false), |p| {
        let on = |a: usize| u32::from(!p.d[a].is_empty()) << a;
        (on(0) | on(1) | on(2), p.samples, p.factor_first)
    });
    for pose in 0..p.poses.as_ref().map_or(1, |p| p.count) {
        let rendered = p.poses.as_ref().filter(|p| !p.render.image[pose]);
        let (form, ax, q, ax_s, q_s) = rendered.map_or((IMAGE, 0, 0, 0, 0), |p| {
            let r = &p.render;
            let (a0, q0) = r.entry((pose, 0), [d, h, w]);
            let (a1, q1) = r.entry((pose, 1), [d, h, w]);
            let at = |t: u64, o: usize| t + 4 * o as u64;
            (r.form as u32, at(t[2], a0), at(t[3], q0), a1 - a0, q1 - q0)
        });
        let mut a = [
            Arg::P(x),
            Arg::P(tmp),
            Arg::P(t[1]),
            Arg::P(ax),
            Arg::P(q),
            Arg::U(form),
            u(ax_s),
            u(q_s),
            Arg::F(pulse_norm()),
            shift_d,
            u(c),
            u(d),
            u(h),
            u(w),
            Arg::L(n as u64),
        ];
        l.run("vm_render", blocks, BLOCK, &mut a)?;
        fft((tmp, tmp), false)?;
        let mut a = [
            Arg::P(tmp),
            Arg::P(out),
            Arg::P(if p.poses.is_some() { t[0] } else { 0 }),
            u(pose),
            Arg::P(t[4]),
            Arg::P(t[5]),
            Arg::U(moving),
            u(samples),
            Arg::U(first.into()),
            shift_d,
            u(c),
            u(d),
            u(h),
            u(w),
            Arg::L(n as u64),
        ];
        l.run("vm_pick", blocks, BLOCK, &mut a)?;
    }
    fft((out, tmp), true)?;
    let scale = (1.0 / dims.iter().product::<usize>() as f64) as f32;
    let mut a = [
        Arg::P(tmp),
        Arg::P(out),
        Arg::F(scale),
        shift_d,
        u(d),
        u(h),
        u(w),
        Arg::L(n as u64),
    ];
    vd.run("vo_unshift", n, &mut a)
}
