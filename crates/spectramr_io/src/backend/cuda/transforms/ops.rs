//! The device bodies: each item's options go through its stage's `Spec` and build, and each op
//! takes the host kernel's plan (`restored`, `spike_voxels`, `ramp`, `bias_terms`).

use crate::backend::cuda::runtime::rt::Arg;
use crate::backend::cuda::transforms::common::{aligned, built, same, u};
use crate::backend::cuda::transforms::{Call, Dev, RBLK};
use crate::core::error::{Error, Result};
use crate::transforms::intensity::bias_terms;
use crate::transforms::kspace::{ramp, restored, spike_voxels};
use crate::transforms::project::intensity_aug::RicianNoise;
use crate::transforms::stage::artifacts::{Ghosting, Spike};
use crate::transforms::stage::gamma_bias::BiasField;

fn spatial(call: &Call) -> [usize; 3] {
    [call.shape[2], call.shape[3], call.shape[4]]
}

/// Table bytes of `call`'s op (its host plan, built and dropped).
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let b = call.shape[0];
    Ok(match call.name {
        "RandomRicianNoise" => aligned(8 * b) + 4 * b,
        "BiasField" | "RandomBiasField" => 8 * bias_plan(call)?.0.len(),
        "Ghosting" | "RandomGhosting" => 4 * 6 * b,
        "Spike" | "RandomSpike" => {
            let p = spike_plan(call)?;
            aligned(4 * p.tab.len()) + aligned(4 * b) + 4 * p.idx.len()
        }
        "RandomMotionBlur" => crate::backend::cuda::transforms::blur::table_bytes(call)?,
        "ElasticDeformation" | "RandomElasticDeformation" => {
            crate::backend::cuda::transforms::elastic::table_bytes(call)?
        }
        "SyntheticLesionTransform" => crate::backend::cuda::transforms::lesion::table_bytes(call)?,
        "Blur" | "RandomBlur" => super::gauss::table_bytes(call)?,
        "Flip" | "RandomFlip" => super::geom::table_bytes(call)?,
        "_NoOpTransform"
        | "_SyncSubjectAttributes"
        | "StampAcquiredExtent"
        | "EnsureSpatialConsistency" => super::common::aligned(4 * call.shape[0]),
        "Affine" | "RandomAffine" => super::affine::table_bytes(call)?,
        "RandomAnisotropy" => super::resample::table_bytes(call)?,
        "ImageNormalizationTransform" => super::image_norm::table_bytes(call),
        "FrameGather"
        | "PhaseShiftTransform"
        | "TemporalFlipTransform"
        | "FrameDropoutTransform" => super::temporal::table_bytes(call)?,
        _ => super::intensity::table_bytes(call)? + super::rescale::table_bytes(call)?,
    })
}

/// `RandomRicianNoise` with each item's stream key and noise level.
pub(super) fn rician(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let b = call.shape[0];
    let seeds = call.seeds.ok_or_else(|| {
        Error::Value("RandomRicianNoise on the device needs each item's stream key".into())
    })?;
    if seeds.len() != b {
        return Err(Error::Value(format!(
            "{} stream keys for {b} items",
            seeds.len()
        )));
    }
    let sig = (0..b)
        .map(|k| built::<RicianNoise>(call, k).map(|o| o.sigma as f32))
        .collect::<Result<Vec<f32>>>()?;
    let ts = dev.table(0, seeds)?;
    let tg = dev.table(aligned(8 * b), &sig)?;
    let n = dev.elems() / b;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(ts),
        Arg::P(tg),
        Arg::L(n as u64),
        u(b),
    ];
    dev.run("tf_rician", b * n.div_ceil(2), &mut a)
}

/// Each item's `bias_terms`, padded with zero terms to the longest: `(table, terms, invert)`.
fn bias_plan(call: &Call) -> Result<(Vec<f64>, usize, bool)> {
    let sp = spatial(call);
    let (mut all, mut inv) = (Vec::new(), Vec::new());
    for k in 0..call.shape[0] {
        let o = built::<BiasField>(call, k)?;
        let (c, ord) = (o.coefficients.get(call.image)?, o.order.get(call.image)?);
        all.push(bias_terms(sp, ord, &c)?);
        inv.push(o.invert);
    }
    let invert = same(&inv, "BiasField's invert")?;
    let terms = all.iter().map(Vec::len).max().unwrap_or(0);
    let per = sp.iter().sum::<usize>();
    let mut tab = Vec::with_capacity(all.len() * terms * per);
    for item in &all {
        for t in item {
            tab.extend(t.iter().flatten());
        }
        tab.resize(tab.len() + (terms - item.len()) * per, 0.0);
    }
    Ok((tab, terms, invert))
}

/// `BiasField`: the field from the host's axis factors, times every channel.
pub(super) fn bias(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (tab, terms, invert) = bias_plan(call)?;
    let t = dev.table(0, &tab)?;
    let [b, c, nx, ny, nz] = call.shape;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(t),
        u(b),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        u(terms),
        Arg::U(invert.into()),
    ];
    dev.run("tf_bias", b * nx * ny * nz, &mut a)
}

fn lift(dev: &Dev, x: u64) -> Result<()> {
    let n = dev.elems();
    let mut a = [Arg::P(x), Arg::P(dev.at(dev.lay.spec)), Arg::L(n as u64)];
    dev.run("tf_lift", n, &mut a)
}

/// `out = Re(spectrum) / N`, or `x` for an item whose flag at `tab[stride k + at]` is set.
fn real_out(dev: &Dev, (x, out): (u64, u64), tab: u64, (stride, at): (usize, usize)) -> Result<()> {
    let n = dev.elems();
    let per = n / dev.shape[0];
    let vox: usize = dev.shape[2..].iter().product();
    let s = (1.0 / vox as f64) as f32;
    let mut a = [
        Arg::P(dev.at(dev.lay.spec)),
        Arg::P(x),
        Arg::P(out),
        Arg::P(tab),
        u(stride),
        u(at),
        Arg::L(per as u64),
        Arg::L(n as u64),
        Arg::F(s),
    ];
    dev.run("tf_real", n, &mut a)
}

/// `Ghosting`: one batched forward FFT, the planes scaled in FFT order, one inverse.
pub(super) fn ghosting(dev: &Dev, call: &Call, io: (u64, u64)) -> Result<()> {
    let sp = spatial(call);
    let mut tab = Vec::with_capacity(6 * call.shape[0]);
    for k in 0..call.shape[0] {
        let o = built::<Ghosting>(call, k)?;
        let img = call.image;
        let (axis, ng) = (o.axis.get(img)? as usize, o.num_ghosts.get(img)? as usize);
        let (i, r) = (o.intensity.get(img)?, o.restore.get(img)?);
        if ng == 0 || i == 0.0 {
            tab.extend([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
            continue;
        }
        if axis > 2 {
            return Err(Error::Value(format!(
                "ghosting axis {axis} must be 0, 1 or 2"
            )));
        }
        let keep = restored(sp[axis], r);
        let w = (1.0 - i) as f32;
        tab.extend([
            axis as f32,
            ng as f32,
            keep.start as f32,
            keep.end as f32,
            w,
            0.0,
        ]);
    }
    let t = dev.table(0, &tab)?;
    if tab.chunks(6).all(|p| p[5] != 0.0) {
        return dev.l.copy(io.1, io.0, 4 * dev.elems());
    }
    lift(dev, io.0)?;
    dev.fft(false)?;
    let [_, c, nx, ny, nz] = call.shape;
    let spec = dev.at(dev.lay.spec);
    let n = dev.elems();
    let mut a = [
        Arg::P(spec),
        Arg::P(t),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        Arg::L(n as u64),
    ];
    dev.run("tf_ghost", n, &mut a)?;
    dev.fft(true)?;
    real_out(dev, io, t, (6, 5))
}

struct SpikePlan {
    tab: Vec<f32>,
    skip: Vec<f32>,
    idx: Vec<u32>,
    slots: usize,
    invert: bool,
}

/// `e^{-2 pi i k h / n}` with `h = n / 2`: the conjugate of the centring shift's phase at the
/// uncentred index `k`, exact for the rational angles 0 and pi.
fn shift_phase(k: usize, n: usize) -> (f64, f64) {
    let m = (k * (n / 2)) % n;
    if m == 0 {
        (1.0, 0.0)
    } else if 2 * m == n {
        (-1.0, 0.0)
    } else {
        let t = -std::f64::consts::TAU * m as f64 / n as f64;
        (t.cos(), t.sin())
    }
}

fn spike_plan(call: &Call) -> Result<SpikePlan> {
    let sp = spatial(call);
    let b = call.shape[0];
    let mut items = Vec::with_capacity(b);
    let mut inv = Vec::with_capacity(b);
    for k in 0..b {
        let o = built::<Spike>(call, k)?;
        let (p, i) = (o.positions.get(call.image)?, o.intensity.get(call.image)?);
        inv.push(o.invert);
        items.push(if i == 0.0 || p.is_empty() {
            None
        } else {
            Some((spike_voxels(&p, sp), i))
        });
    }
    let invert = same(&inv, "Spike's invert")?;
    let slots = items
        .iter()
        .flatten()
        .map(|(v, _)| v.len())
        .max()
        .unwrap_or(0);
    let (mut tab, mut idx) = (vec![0f32; 6 * b * slots], vec![0u32; b * slots]);
    let mut skip = vec![1f32; b];
    for (k, item) in items.iter().enumerate() {
        let Some((vox, i)) = item else { continue };
        skip[k] = 0.0;
        for (s, at) in vox.iter().enumerate() {
            let un = [0, 1, 2].map(|a| (at[a] + sp[a] - sp[a] / 2) % sp[a]);
            let (mut pr, mut pi) = (1.0f64, 0.0f64);
            for a in 0..3 {
                let (c, si) = shift_phase(un[a], sp[a]);
                (pr, pi) = (pr * c - pi * si, pr * si + pi * c);
            }
            let r = ramp(sp, *at);
            let q = 6 * (k * slots + s);
            tab[q..q + 6].copy_from_slice(&[1.0, *i as f32, r.re, r.im, pr as f32, pi as f32]);
            idx[k * slots + s] = u32::try_from((un[0] * sp[1] + un[1]) * sp[2] + un[2])
                .map_err(|_| Error::Unsupported("a spike index exceeds 32 bits".into()))?;
        }
    }
    Ok(SpikePlan {
        tab,
        skip,
        idx,
        slots,
        invert,
    })
}

/// `Spike`: one batched forward FFT; per spike, the channel peak (re-read after each spike, as
/// the host does) and the spike added at its uncentred voxel; one inverse.
pub(super) fn spike(dev: &Dev, call: &Call, io: (u64, u64)) -> Result<()> {
    let p = spike_plan(call)?;
    let [b, c, ..] = call.shape;
    let t = dev.table(0, &p.tab)?;
    let off = aligned(4 * p.tab.len());
    let ts = dev.table(off, &p.skip)?;
    let ti = dev.table(off + aligned(4 * b), &p.idx)?;
    if p.slots == 0 {
        return dev.l.copy(io.1, io.0, 4 * dev.elems());
    }
    lift(dev, io.0)?;
    dev.fft(false)?;
    let (spec, part) = (dev.at(dev.lay.spec), dev.at(dev.lay.part));
    let per = dev.elems() / (b * c);
    for step in 0..p.slots {
        let mut a = [Arg::P(spec), Arg::P(part), Arg::L(per as u64)];
        dev.l
            .run("tf_peak", (RBLK as u32, (b * c) as u32), 256, &mut a)?;
        let mut a = [
            Arg::P(spec),
            Arg::P(part),
            Arg::P(t),
            Arg::P(ti),
            u(b * c),
            u(c),
            u(p.slots),
            u(step),
            Arg::L(per as u64),
            Arg::U(p.invert.into()),
        ];
        dev.run("tf_spike", b * c, &mut a)?;
    }
    dev.fft(true)?;
    real_out(dev, io, ts, (1, 0))
}
