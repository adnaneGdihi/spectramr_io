//! The volume degradations (`degrade::volume`) on a `(B, C, D, H, W)` device batch: the host's
//! checks, draws and plan (`volume::check`, `VolRun::plan`, the one owner of every table), then
//! NVRTC kernels (`volume.cu`), cuFFT and cuBLAS on torch's stream. Nothing is copied to the host
//! and nothing waits: the plan's tables go up through the pinned staging slot.
//!
//! - `through_plane_pve`: multislice one taps pass along D (float64 sums, as the host); 3-D the kz
//!   window as its `D x D` map along D (`pve::window_matrix`, one CGEMM per `(b, c)`), where the
//!   host takes a centred FFT, the window and the inverse (agreement to the FFT's rounding);
//! - `slice_crosstalk`, `inflow_enhancement`: one pass of per-slice gains (bitwise given the plan);
//! - `off_resonance_slice_shift`: the seeded field on the device (bitwise `cos`), its per-sample
//!   peak by exact float-bit atomics, then the slab coverage (3-D) or the trilinear pull-back
//!   along D (multislice, torch's `grid_sample` rule, bitwise given the grid);
//! - `spin_history`: per shot and pass one state render, one forward cuFFT and the pick of the
//!   shot's lines (`acc = k_a + q^n k_b`, accumulated in place), then one inverse cuFFT; the
//!   centring shifts are folded into the render and output indexing.
//!
//! The noise family is in [`noise`], the receive chain in [`receive`], the 3-D k-space mask and
//! window axes and `iq_ghost` in [`kspace`], `fov_foldover` and 3-D CS in [`sequence`] (the
//! sequence blurs are line factors of [`kspace`]), the motion axes in [`motion`], the transmit,
//! contrast and parallel-imaging axes in [`contrast`], the metal, chemical-shift, flow and
//! gradient-hardware axes in [`chemistry`]; the folded axes (`volume::per_slice`) are the 2-D
//! device stage on `(B, C D, H, W)`.
//! sequence blurs are line factors of [`kspace`]); the folded axes (`volume::per_slice`) are the 2-D
//! device stage on `(B, C D, H, W)`. The field and geometry axes are in [`field_maps`].
//!
//! A real input is lifted to complex once and `|y|` returned, as the host does, except by a plan that
//! keeps its sign. Workspace:
//! [`Regions`]; it is sized from the same plan, so a workspace query runs the host plan too.

use super::dev::{abs_n, lift_n};
use super::module::MODULE;
use crate::backend::cuda::degrade::{self as cuda, BLOCK, Buffers, RBLK, WsCtx};
use crate::backend::cuda::runtime::common::{aligned, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::runtime::{cublas, plan};
use crate::backend::cuda::status;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::C32;
use crate::degrade::volume::geometry::Mode;
use crate::degrade::volume::plan::{ShiftField, ShiftPlan, Vessels, VolPlan};
use crate::degrade::volume::pve::window_matrix;
use crate::degrade::volume::receive::ReceivePlan;
use crate::degrade::volume::{VolumeCall, check, fields, per_slice};
use crate::degrade::{Draws, Inputs, Source};
use crate::kernels::math::axis::linspace_f32;
use moves::{history, shift};

mod chemistry;
mod collagen;
pub(in crate::backend::cuda) mod contrast;
mod field_maps;
mod kspace;
mod metal;
pub(crate) mod motion;
mod moves;
mod noise;
mod receive;
mod sequence;

/// Byte offsets into the caller's workspace, each 256-byte aligned.
#[derive(Clone, Copy, Debug, Default)]
struct Regions {
    lift: usize,
    lift_out: usize,
    tmp: usize,
    field: usize,
    peak: usize,
    fft: (usize, usize),
    blas: usize,
    tab: usize,
    bytes: usize,
    /// The 2-D stage's workspace, or the centred FFT's complex scratch.
    tmp_bytes: usize,
    part: usize,
    hit: usize,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn complex_bits(v: &[C32]) -> Vec<u32> {
    v.iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

/// The plan's tables in upload order, as 32-bit words.
fn tables(plan: &VolPlan, [_, _, d, h, w]: [usize; 5], volume: bool) -> Vec<Vec<u32>> {
    let lin = || {
        [d, h, w]
            .into_iter()
            .map(|n| bits(&linspace_f32(-1.0, 1.0, n)))
    };
    match plan {
        VolPlan::Same => vec![],
        VolPlan::Taps(t) | VolPlan::SliceGain(t) => vec![bits(t)],
        VolPlan::KzWindow(win) => {
            let m = window_matrix(win);
            vec![complex_bits(&m)]
        }
        VolPlan::Gaussian { .. } | VolPlan::Rician { .. } | VolPlan::Spike(_) => Vec::new(),
        VolPlan::Receive(p) => receive::tables(p),
        VolPlan::Tones(p) => vec![complex_bits(&p.weights), complex_bits(&p.tone)],
        VolPlan::Apodize(p) => vec![bits(&p.window)],
        VolPlan::Kspace(p) => kspace::tables(p, [d, h, w]),
        // It uploads its own: their places depend on the axis.
        VolPlan::Ghost { .. } | VolPlan::Contrast(_) => Vec::new(),
        VolPlan::Fold(_) => sequence::fold_tables([d, h]),
        VolPlan::Cs(p) => sequence::cs_tables(p),
        VolPlan::Motion(p) => motion::tables(p, [d, h, w]),
        VolPlan::Chemistry(p) => chemistry::tables(p, [d, h, w], volume),
        VolPlan::Field(p) => field_maps::tables(p, [d, h, w]),
        VolPlan::Shift(p) => {
            let src = match &p.field {
                ShiftField::Hz(f) => bits(f),
                ShiftField::Seeded { modes, .. } => bits(modes),
            };
            let mut t = vec![src];
            t.extend(lin());
            t.extend([d, h, w].into_iter().map(|n| bits(&fields::axis(n))));
            t
        }
        VolPlan::History(p) => {
            let shots = p.shots.iter().map(|&s| s as u32).collect();
            let mut t = vec![shots, bits(&p.qn), bits(&p.dz), bits(&p.tables)];
            t.extend(lin());
            t
        }
        VolPlan::Inflow(p) => {
            vec![bits(&p.gain), vessel_bits(&p.vessels)]
        }
    }
}

fn regions(
    plan: Option<&VolPlan>,
    tabs: &[Vec<u32>],
    shape: [usize; 5],
    real: bool,
    ordinal: i32,
    volume: bool,
    folded: usize,
) -> Result<Regions> {
    let [b, c, d, h, w] = shape;
    let n = shape.iter().product::<usize>();
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    let mut r = Regions {
        lift: take(if real { 8 * n } else { 0 }),
        lift_out: take(if real { 8 * n } else { 0 }),
        ..Regions::default()
    };
    match plan {
        Some(VolPlan::History(p)) => {
            r.tmp = take(8 * n);
            let fft = if p.multislice {
                plan::work_bytes_at(ordinal, &[h, w], b * c * d, plan::Precision::C64)?
            } else {
                plan::work_bytes_at(ordinal, &[d, h, w], b * c, plan::Precision::C64)?
            };
            r.fft = (take(fft), fft);
        }
        Some(VolPlan::Shift(ShiftPlan {
            field: ShiftField::Seeded { .. },
            ..
        })) => {
            r.field = take(4 * b * d * h * w);
            r.peak = take(4 * b);
        }
        Some(VolPlan::KzWindow(_)) => r.blas = take(cublas::WORK_BYTES),
        Some(
            VolPlan::Gaussian { .. }
            | VolPlan::Rician { .. }
            | VolPlan::Receive(ReceivePlan::Corr { .. }),
        ) => {
            r.tmp_bytes = folded;
            r.tmp = take(folded);
        }
        Some(VolPlan::Ghost { .. }) => {
            r.part = take(4 * b * RBLK);
            r.peak = take(4 * b);
        }
        Some(VolPlan::Motion(_) | VolPlan::Kspace(_)) => {
            if matches!(plan, Some(VolPlan::Motion(_))) {
                r.tmp = take(8 * n);
            }
            let (dims, batch) = noise::grid(shape, volume);
            let fft = plan::work_bytes_at(ordinal, &dims, batch, plan::Precision::C64)?;
            r.fft = (take(fft), fft);
        }
        Some(VolPlan::Tones(_) | VolPlan::Apodize(_) | VolPlan::Spike(_) | VolPlan::Receive(_)) => {
            r.tmp_bytes = 8 * n;
            r.tmp = take(8 * n);
            let (dims, batch) = noise::grid(shape, volume);
            let fft = plan::work_bytes_at(ordinal, &dims, batch, plan::Precision::C64)?;
            r.fft = (take(fft), fft);
            r.part = take(8 * b * RBLK);
            r.peak = take(4 * b);
            r.hit = take(4 * b);
        }
        Some(VolPlan::Fold(_)) => {
            let (bytes, work) = sequence::fold_bytes(shape, ordinal)?;
            r.tmp = take(bytes);
            r.fft = (take(work), work);
        }
        Some(VolPlan::Contrast(p)) => {
            r.tmp_bytes = contrast::bytes(p, shape, ordinal)?;
            r.tmp = take(r.tmp_bytes);
        }
        Some(VolPlan::Cs(p)) => {
            let (bytes, work) = sequence::cs_bytes(shape, p, ordinal)?;
            r.tmp = take(bytes);
            r.fft = (take(work), work);
        }
        Some(VolPlan::Chemistry(p)) => {
            chemistry::regions(p, shape, (volume, ordinal), &mut r, &mut take)?;
        }
        Some(VolPlan::Field(p)) => {
            let (bytes, work) = field_maps::bytes(p, shape, ordinal)?;
            r.tmp = take(bytes);
            r.fft = (take(work), work);
        }
        _ => {}
    }
    r.tab = take(0);
    for t in tabs {
        take(4 * t.len());
    }
    r.bytes = take(0);
    Ok(r)
}

/// A real input is lifted to complex unless the op keeps its sign.
fn lifted(plan: Option<&VolPlan>, real: bool) -> bool {
    real && !plan.is_some_and(VolPlan::keeps_real)
}

/// The call's host plan (after every host check), its tables and the workspace regions: the one
/// rule of [`volume_workspace`] and [`apply_volume`].
fn prepared(
    call: &VolumeCall,
    real: bool,
    ordinal: i32,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<(Option<VolPlan>, Vec<Vec<u32>>, Regions)> {
    if call.shape.iter().any(|&s| u32::try_from(s).is_err()) {
        return Err(Error::Value(format!(
            "shape {:?} must have every dimension below 2^32",
            call.shape
        )));
    }
    let draws = Draws::default();
    let n = call.shape.iter().product();
    let plan = check(call, (n, n), true, opts, &draws, inputs)?.plan(call)?;
    let volume = call.geometry.mode == Mode::Volume3d;
    let tabs = plan
        .as_ref()
        .map_or(Vec::new(), |p| tables(p, call.shape, volume));
    let folded = match plan {
        Some(
            VolPlan::Gaussian { .. }
            | VolPlan::Rician { .. }
            | VolPlan::Receive(ReceivePlan::Corr { .. }),
        ) => noise::folded_bytes(call, ordinal, opts, inputs)?,
        _ => 0,
    };
    let r = regions(
        plan.as_ref(),
        &tabs,
        call.shape,
        lifted(plan.as_ref(), real),
        ordinal,
        volume,
        folded,
    )?;
    Ok((plan, tabs, r))
}

/// The workspace bytes of `call` on `real` (float32) input on device `ordinal`.
pub fn volume_workspace(
    call: &VolumeCall,
    real: bool,
    ordinal: i32,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<usize> {
    if per_slice::applies(call) {
        let (two_d, folded) = per_slice::fold(call, inputs)?;
        let shapes = (&folded).into();
        let ws = WsCtx {
            ordinal,
            inputs: &shapes,
        };
        return Ok(cuda::workspace(&two_d, real, &ws, opts)?.bytes);
    }
    let (_, _, r) = prepared(call, real, ordinal, opts, inputs)?;
    super::dev::fits(ordinal, r.bytes, call.name, "its shape")?;
    Ok(r.bytes)
}

/// One volume call's launch context.
struct Vd {
    l: Launch,
    ordinal: i32,
    stream: u64,
    /// The input's dtype is float32 (read by the ops that keep it: the others see the lift).
    real: bool,
    shape: [usize; 5],
    ws: u64,
    r: Regions,
    tabs: Vec<u64>,
    status: u64,
    theta: f64,
}

impl Vd {
    fn at(&self, o: usize) -> u64 {
        self.ws + o as u64
    }
    fn n(&self) -> usize {
        self.shape.iter().product()
    }
    fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        self.l.run(name, grid_checked(n)?, BLOCK, args)
    }
}

/// `call` on the device batch `buffers.x` into `buffers.out` (same shape and dtype, not
/// overlapping), enqueued on `stream`, as [`crate::degrade::volume::apply_volume`] would.
pub fn apply_volume(
    call: &VolumeCall,
    real: bool,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<()> {
    if per_slice::applies(call) {
        let (two_d, folded) = per_slice::fold(call, inputs)?;
        return cuda::apply(&two_d, real, (ordinal, stream), buffers, opts, &folded);
    }
    let Buffers {
        x,
        out,
        workspace: ws,
        status,
        record,
    } = buffers;
    let n: usize = call.shape.iter().product();
    let (plan, tabs, r) = prepared(call, real, ordinal, opts, inputs)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let bytes = n * if real { 4 } else { 8 };
    l.check_extent(x, bytes, "x")?;
    l.check_extent(out, bytes, "out")?;
    l.check_extent(ws.0, ws.1, "workspace")?;
    if ws.1 < r.bytes {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the call needs {}",
            ws.1, r.bytes
        )));
    }
    cuda::arm_status(&l, Source::Registry, call.name, call.shape[0], status)?;
    let mut vd = Vd {
        l,
        ordinal,
        stream,
        real,
        shape: call.shape,
        ws: ws.0,
        r,
        tabs: Vec::new(),
        status,
        theta: call.theta,
    };
    let mut o = r.tab;
    for t in &tabs {
        vd.l.upload(vd.at(o), t)?;
        vd.tabs.push(vd.at(o));
        o += aligned(4 * t.len());
    }
    let lift = lifted(plan.as_ref(), real);
    let (xc, oc) = if lift {
        let (a, b) = (vd.at(r.lift), vd.at(r.lift_out));
        lift_n(&vd.l, n, x, a)?;
        (a, b)
    } else {
        (x, out)
    };
    let done = match &plan {
        None | Some(VolPlan::Same) => xc,
        Some(p) => {
            match p {
                VolPlan::Gaussian { .. }
                | VolPlan::Rician { .. }
                | VolPlan::Receive(ReceivePlan::Corr { .. }) => {
                    noise::run_folded(&vd, call, stream, opts, inputs, (xc, oc))?;
                }
                _ => body(&vd, p, call.geometry.mode == Mode::Volume3d, (xc, oc))?,
            }
            oc
        }
    };
    match (lift, done == xc) {
        (true, _) => abs_n(&vd.l, n, done, out)?,
        (false, true) => vd.l.copy(out, x, bytes)?,
        (false, false) => {}
    }
    status::fold((ordinal, stream), (status, 0), call.shape[0], record)
}

/// The vessel weights' table.
fn vessel_bits(v: &Vessels) -> Vec<u32> {
    match v {
        Vessels::Discs(v) | Vessels::Map { values: v, .. } => bits(v),
    }
}

/// The vessel weights' kernel arguments: the table at `t`, whether it holds discs, and its strides.
fn vessel_args(t: u64, v: &Vessels) -> Vec<Arg> {
    let (discs, strides) = match v {
        Vessels::Discs(_) => (1, [0usize; 5]),
        Vessels::Map { strides, .. } => (0, *strides),
    };
    let mut a = vec![Arg::P(t), Arg::U(discs)];
    a.extend(strides.map(|s| Arg::L(s as u64)));
    a
}

fn body(vd: &Vd, p: &VolPlan, volume: bool, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let n = vd.n();
    let plane = (h * w) as u64;
    let t = &vd.tabs;
    match p {
        VolPlan::Same => Err(Error::Value("the identity runs no kernel".into())),
        VolPlan::Gaussian { .. } | VolPlan::Rician { .. } => Err(Error::Value(
            "the folded noise axes run the 2-D stage".into(),
        )),
        VolPlan::Receive(rp) => receive::run(vd, volume, rp, (x, out)),
        VolPlan::Tones(tp) => noise::tones(vd, volume, tp, (x, out)),
        VolPlan::Apodize(ap) => noise::apodize(vd, volume, ap, (x, out)),
        VolPlan::Spike(sp) => noise::spike(vd, sp, (x, out)),
        VolPlan::Kspace(kp) => kspace::run(vd, kp, (x, out)),
        &VolPlan::Ghost { dc, iq } => kspace::ghost(vd, (dc, iq), (x, out)),
        &VolPlan::Fold(fp) => sequence::fold(vd, fp, (x, out)),
        VolPlan::Cs(cp) => sequence::cs(vd, cp, (x, out)),
        VolPlan::Motion(mp) => motion::run(vd, mp, volume, (x, out)),
        VolPlan::Contrast(cp) => contrast::run(vd, cp, (x, out)),
        VolPlan::Chemistry(p) => chemistry::run(vd, volume, p, (x, out)),
        VolPlan::Field(fp) => field_maps::run(vd, fp, (x, out)),
        VolPlan::Taps(taps) => {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(t[0]),
                u(taps.len()),
                u(d),
                Arg::L(plane),
                Arg::L(n as u64),
            ];
            vd.run("vo_taps", n, &mut a)
        }
        VolPlan::SliceGain(_) => {
            let mut a = [
                Arg::P(x),
                Arg::P(out),
                Arg::P(t[0]),
                u(d),
                Arg::L(plane),
                Arg::L(n as u64),
            ];
            vd.run("vo_gain", n, &mut a)
        }
        VolPlan::KzWindow(_) => {
            let per = 8 * d * h * w;
            for bc in 0..b * c {
                let off = (bc * per) as u64;
                cublas::cgemm(
                    &vd.l,
                    vd.ordinal,
                    (h * w, d, d),
                    (x + off, h * w),
                    (t[0], d),
                    (out + off, h * w),
                    vd.at(vd.r.blas),
                )?;
            }
            Ok(())
        }
        VolPlan::Shift(s) => shift(vd, s, (x, out)),
        VolPlan::History(hp) => history(vd, hp, (x, out)),
        VolPlan::Inflow(ip) => {
            let mut a = vec![Arg::P(x), Arg::P(out), Arg::P(t[0])];
            a.extend(vessel_args(t[1], &ip.vessels));
            a.extend([u(c), u(d), u(h), u(w), Arg::L(n as u64)]);
            vd.run("vo_inflow", n, &mut a)
        }
    }
}
