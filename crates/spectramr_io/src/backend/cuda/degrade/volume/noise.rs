//! The noise family on the device. `complex_gaussian` and `rician` are the 2-D kernels on
//! `(B, C, D H, W)`; `emi`, `resolution_snr` and `spike` run the host's plan on the centred k-space
//! (a shift pass, cuFFT over the encoded axes, a shift pass).

use super::Vd;
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::degrade::{self as cuda, BLOCK, Buffers, RBLK, WsCtx};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::interference::AMPLITUDE;
use crate::degrade::volume::VolumeCall;
use crate::degrade::volume::noise::{ApodPlan, SpikePlan, TonePlan};
use crate::degrade::{Call, Inputs, Source};

/// `call` as the 2-D axis on the folded `(B, C, D H, W)`.
fn folded<'a>(call: &VolumeCall<'a>) -> Call<'a> {
    let [b, c, d, h, w] = call.shape;
    Call {
        source: Source::Registry,
        name: call.name,
        shape: [b, c, d * h, w],
        theta: call.theta,
        master_seed: call.master_seed,
        threads: call.threads,
        pool: None,
        chain: &[],
    }
}

/// The 2-D stage's workspace for [`run_folded`].
pub(super) fn folded_bytes(
    call: &VolumeCall,
    ordinal: i32,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<usize> {
    let shapes = inputs.into();
    let ws = WsCtx {
        ordinal,
        inputs: &shapes,
    };
    Ok(cuda::workspace(&folded(call), false, &ws, opts)?.bytes)
}

pub(super) fn run_folded(
    vd: &Vd,
    call: &VolumeCall,
    stream: u64,
    opts: &[(String, Meta)],
    inputs: &Inputs,
    (x, out): (u64, u64),
) -> Result<()> {
    let buffers = Buffers {
        x,
        out,
        workspace: (vd.at(vd.r.tmp), vd.r.tmp_bytes),
        status: 0,
        record: Default::default(),
    };
    cuda::apply(
        &folded(call),
        false,
        (vd.ordinal, stream),
        buffers,
        opts,
        inputs,
    )
}

/// The encoded axes' cuFFT dims and batch.
pub(super) fn grid([b, c, d, h, w]: [usize; 5], volume: bool) -> (Vec<usize>, usize) {
    if volume {
        (vec![d, h, w], b * c)
    } else {
        (vec![h, w], b * c * d)
    }
}

/// The centred unitary FFT over the encoded axes of `src` into `dst` (equal for in place).
pub(super) fn centred(vd: &Vd, volume: bool, (src, dst): (u64, u64), inverse: bool) -> Result<()> {
    let [_, _, d, h, w] = vd.shape;
    let (dims, batch) = grid(vd.shape, volume);
    let tmp = vd.at(vd.r.tmp);
    let n = vd.n();
    let roll = |from: u64, to: u64, s: [usize; 3], g: f32| {
        let mut a = [
            Arg::P(from),
            Arg::P(to),
            u(s[0]),
            u(s[1]),
            u(s[2]),
            u(d),
            u(h),
            u(w),
            Arg::F(g),
            Arg::L(n as u64),
        ];
        vd.run("vo_roll", n, &mut a)
    };
    let kz = |s: usize| if volume { s } else { 0 };
    roll(src, tmp, [kz(d / 2), h / 2, w / 2], 1.0)?;
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    plan::fftn(&vd.l, vd.ordinal, &dims, batch, (tmp, tmp), work, inverse)?;
    let total: usize = dims.iter().product();
    let g = (1.0 / (total as f64).sqrt()) as f32;
    roll(tmp, dst, [kz(d - d / 2), h - h / 2, w - w / 2], g)
}

/// `f` times each sample's RMS of `k`, floored at `lo`, into the sigma region.
pub(super) fn rms(vd: &Vd, k: u64, f: f32, lo: f32) -> Result<u64> {
    let b = vd.shape[0];
    let per = vd.n() / b;
    let (part, sigma) = (vd.at(vd.r.part), vd.at(vd.r.peak));
    let mut a = [Arg::P(k), Arg::P(part), Arg::L(per as u64), Arg::F(1.0)];
    vd.l.run("st_sumsq", (RBLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(part),
        Arg::P(sigma),
        u(b),
        Arg::D(per as f64),
        Arg::F(f),
        Arg::F(lo),
    ];
    vd.run("st_sigma", b, &mut a)?;
    Ok(sigma)
}

pub(super) fn tones(vd: &Vd, volume: bool, p: &TonePlan, (x, out): (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let n = vd.n();
    centred(vd, volume, (x, out), false)?;
    let g = rms(vd, out, p.ratio as f32, f32::NEG_INFINITY)?;
    let mut a = [
        Arg::P(out),
        Arg::P(vd.tabs[0]),
        Arg::P(vd.tabs[1]),
        Arg::P(g),
        u(c),
        u(d * h),
        u(w),
        u(p.j),
        Arg::L(n as u64),
    ];
    vd.run("vo_tones", n, &mut a)?;
    centred(vd, volume, (out, out), true)
}

pub(super) fn apodize(vd: &Vd, volume: bool, p: &ApodPlan, (x, out): (u64, u64)) -> Result<()> {
    let (Some((seed, stride, off_re)), Some((_, _, off_im))) = p.draws else {
        return Err(native_only());
    };
    let b = vd.shape[0];
    let n = vd.n();
    let (tf, den, root2) = p.scales;
    centred(vd, volume, (x, out), false)?;
    let sigma = rms(vd, out, 1.0, 1e-8)?;
    let mut a = [Arg::P(sigma), u(b), Arg::F(tf), Arg::F(den), Arg::F(root2)];
    vd.run("ka_res_sigma", b, &mut a)?;
    if !p.window.is_empty() {
        let mut a = [
            Arg::P(out),
            Arg::P(vd.tabs[0]),
            Arg::L(p.window.len() as u64),
            Arg::L(n as u64),
        ];
        vd.run("vo_window", n, &mut a)?;
    }
    let mut a = [
        Arg::P(out),
        Arg::P(out),
        Arg::P(sigma),
        Arg::L(n as u64),
        Arg::L((n / b) as u64),
        u(1),
        Arg::U(0),
        Arg::L(seed),
        Arg::L(stride),
        Arg::L(off_re),
        Arg::L(off_im),
    ];
    vd.run("ns_add", n, &mut a)?;
    centred(vd, volume, (out, out), true)
}

/// With no hit anywhere `x` is returned, as the host's (decided on the device).
pub(super) fn spike(vd: &Vd, p: &SpikePlan, (x, out): (u64, u64)) -> Result<()> {
    let Some((seed, stride, off)) = p.draws else {
        return Err(native_only());
    };
    let [b, c, d, h, w] = vd.shape;
    let m = d * h * w;
    let n = vd.n();
    let hit = vd.at(vd.r.hit);
    vd.l.zero(hit, 4 * b)?;
    let mut a = [
        Arg::P(hit),
        u(b),
        Arg::L(m as u64),
        Arg::L(stride),
        Arg::L(off),
        Arg::F(p.p),
        Arg::L(seed),
    ];
    vd.run("ka_spike_hits", b * m, &mut a)?;
    centred(vd, true, (x, out), false)?;
    let scale = rms(vd, out, AMPLITUDE, 1e-8)?;
    let mut a = [
        Arg::P(out),
        Arg::P(scale),
        u(c),
        Arg::L(m as u64),
        Arg::L(stride),
        Arg::L(off),
        Arg::F(p.p),
        Arg::L(seed),
        Arg::L(n as u64),
    ];
    vd.run("vo_spike", n, &mut a)?;
    centred(vd, true, (out, out), true)?;
    let mut a = [Arg::P(x), Arg::P(out), Arg::P(hit), u(b), Arg::L(n as u64)];
    vd.run("ka_keep_if_none", n, &mut a)
}
