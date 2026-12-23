//! `fov_foldover` and 3-D `cs_recon_artifacts` (`volume::sequence`, `volume::cs`) on the device.
//! The fold runs the 2-D passes (`cuda::fold`) on `(B, C, D, H W)` and `(B, C D, H, W)`. CS runs
//! the ISTA loop with 3-D cuFFTs (the centring shifts cancel around the mask, held in FFT order),
//! the host's Haar products one level and all three axes per launch, and the threshold of
//! [`signal_levels`]. A volume holding a non-finite value comes out NaN throughout.

use super::kspace::unshifted;
use super::{MODULE, Vd, bits};
use crate::backend::cuda::degrade::fold::{Lines, filter, profile, support};
use crate::backend::cuda::degrade::levels::{Levels, signal_levels};
use crate::backend::cuda::degrade::{Dev, Layout};
use crate::backend::cuda::runtime::common::{aligned, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::Result;
use crate::degrade::kspace::centred_freqs;
use crate::degrade::volume::cs::Cs3Plan;
use crate::degrade::volume::sequence::FoldPlan;

/// `centred_freqs(3 D)` and `(3 H)`.
pub(super) fn fold_tables([d, h]: [usize; 2]) -> Vec<Vec<u32>> {
    [d, h]
        .into_iter()
        .map(|n| bits(&centred_freqs(3 * n)))
        .collect()
}

/// The fold's scratch regions: padded planes, row partials, profiles, support.
fn fold_regions([b, c, d, h, w]: [usize; 5]) -> [usize; 4] {
    [
        aligned(24 * b * c * d * h * w),
        aligned(8 * b * c * d * h),
        aligned(8 * b * d.max(h)),
        aligned(12 * b),
    ]
}

/// `(scratch, cuFFT work)` bytes of the fold.
pub(super) fn fold_bytes(shape: [usize; 5], ordinal: i32) -> Result<(usize, usize)> {
    let [b, c, d, h, w] = shape;
    let kz = plan::work_bytes_at(ordinal, &[3 * d], b * c * h * w, plan::Precision::C64)?;
    let ky = plan::work_bytes_at(ordinal, &[3 * h], b * c * d * w, plan::Precision::C64)?;
    let [t, part, prof, sup] = fold_regions(shape);
    // Two supports: kz's is computed before either fold overwrites the input.
    Ok((t + part + prof + 2 * sup, kz.max(ky)))
}

pub(super) fn fold(vd: &Vd, p: FoldPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let [tb, pb, fb, sb] = fold_regions(vd.shape);
    let t = vd.at(vd.r.tmp);
    let part = t + tb as u64;
    let prof = part + pb as u64;
    let sup_z = prof + fb as u64;
    let sup_y = sup_z + sb as u64;
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    if p.kz {
        // Row sums over W first, so one thread never sums a whole slice.
        profile(&vd.l, [b * c * d, 1, h, w], vd.real, x, part)?;
        let mut a = [Arg::P(part), Arg::P(prof), u(b), u(c), u(d), u(h)];
        vd.run("vo_prof_z", b * d, &mut a)?;
        support(&vd.l, (b, d), p.shrink, prof, sup_z)?;
    }
    if p.ky {
        profile(&vd.l, [b, c * d, h, w], vd.real, x, prof)?;
        support(&vd.l, (b, h), p.shrink, prof, sup_y)?;
    }
    let mut src = x;
    let passes = [
        (p.kz, [b, c, d, h * w], sup_z, vd.tabs[0]),
        (p.ky, [b, c * d, h, w], sup_y, vd.tabs[1]),
    ];
    for (run, shape, sup, freqs) in passes {
        if run {
            let lines = Lines {
                shape,
                real: vd.real,
                t,
                work,
                sup,
                freqs,
            };
            filter(&vd.l, vd.ordinal, &lines, (src, out))?;
            src = out;
        }
    }
    Ok(())
}

/// The mask in FFT order over the padded `(D, H)`.
pub(super) fn cs_tables(p: &Cs3Plan) -> Vec<Vec<u32>> {
    let [d, h, _] = p.dims;
    vec![bits(&unshifted(&p.mask, [d, h], |m| m))]
}

/// Offsets of the CS scratch: estimate, measurement, Haar buffer, keys, levels; and the total.
fn cs_regions([b, c, d, h, w]: [usize; 5], dims: [usize; 3]) -> ([usize; 4], usize, usize) {
    let planes = 8 * b * c * dims.iter().product::<usize>();
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    let buffers = [
        take(planes),
        take(planes),
        take(planes),
        take(4 * b * c * d * h * w),
    ];
    let lv = at;
    (buffers, lv, lv + Levels::new(0, b, b * c).bytes)
}

/// `(scratch, cuFFT work)` bytes of the CS loop.
pub(super) fn cs_bytes(shape: [usize; 5], p: &Cs3Plan, ordinal: i32) -> Result<(usize, usize)> {
    let batch = shape[0] * shape[1];
    let work = plan::work_bytes_at(ordinal, &p.dims, batch, plan::Precision::C64)?;
    Ok((cs_regions(shape, p.dims).2, work))
}

/// The 2-D stage's device view of the volume, for [`signal_levels`].
fn level_dev(vd: &Vd) -> Result<Dev> {
    let [b, c, d, h, w] = vd.shape;
    let lay = Layout {
        buf: 0,
        lift: 0,
        lift_out: 0,
        tab: 0,
        tab_bytes: 0,
        part: 0,
        sigma: 0,
        fft: 0,
        fft_bytes: 0,
        extra: 0,
        extra_bytes: 0,
        bytes: 0,
    };
    Ok(Dev {
        l: Launch::new(&MODULE, vd.ordinal, vd.stream)?,
        ordinal: vd.ordinal,
        shape: [b, c, d, h * w],
        ws: vd.ws,
        lay,
        status: 0,
    })
}

/// One Haar level of every volume's leading `block`: all three axes into `tmp`, the block back.
fn haar_level(
    vd: &Vd,
    (z, tmp): (u64, u64),
    dims: [usize; 3],
    level: usize,
    inverse: bool,
) -> Result<()> {
    let volumes = vd.shape[0] * vd.shape[1];
    let block = dims.map(|n| n >> level);
    let cells: usize = block.iter().product();
    let head = |src: u64, dst: u64| {
        let mut a = vec![Arg::P(src), Arg::P(dst)];
        a.extend(dims.iter().chain(&block).map(|&n| u(n)));
        a
    };
    let mut a = head(z, tmp);
    a.extend([Arg::U(inverse.into()), Arg::L((volumes * cells / 8) as u64)]);
    vd.run("vo_haar3", volumes * cells / 8, &mut a)?;
    let mut a = head(tmp, z);
    a.push(Arg::L((volumes * cells) as u64));
    vd.run("vo_block_copy", volumes * cells, &mut a)
}

pub(super) fn cs(vd: &Vd, p: &Cs3Plan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let [dp, hp, wp] = p.dims;
    let ([xs, ys, tmp, keys], lv, _) = cs_regions(vd.shape, p.dims);
    let base = vd.r.tmp;
    let at = |o: usize| vd.at(base + o);
    let (xs, ys, tmp) = (at(xs), at(ys), at(tmp));
    let lv = Levels::new(base + lv, b, b * c);
    let dev = level_dev(vd)?;
    signal_levels(&dev, &lv, x, at(keys), p.scale as f32)?;
    let vol = dp * hp * wp;
    let total = b * c * vol;
    let n = Arg::L(total as u64);
    let dims = [u(dp), u(hp), u(wp)];
    let mut a = vec![Arg::P(x), Arg::P(xs), u(d), u(h), u(w)];
    a.extend(dims);
    a.push(n);
    vd.run("vo_cs_pad", total, &mut a)?;
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    let fft =
        |inverse: bool| plan::fftn(&vd.l, vd.ordinal, &p.dims, b * c, (xs, xs), work, inverse);
    let data = |measure: bool| {
        let mut a = [
            Arg::P(xs),
            Arg::P(ys),
            Arg::P(vd.tabs[0]),
            u(dp * hp),
            u(wp),
            Arg::U(measure.into()),
            n,
        ];
        vd.run("vo_cs_dc", total, &mut a)
    };
    let inverse = || -> Result<()> {
        fft(true)?;
        let s = (1.0 / vol as f64) as f32;
        vd.run("cs_scale", total, &mut [Arg::P(xs), Arg::F(s), n])
    };
    fft(false)?;
    data(true)?;
    inverse()?;
    let lam = Arg::P(vd.at(lv.lam));
    for _ in 0..p.iterations {
        fft(false)?;
        data(false)?;
        inverse()?;
        if p.levels == 0 {
            continue;
        }
        for l in 0..p.levels {
            haar_level(vd, (xs, tmp), p.dims, l, false)?;
        }
        let mut a = vec![Arg::P(xs), lam, u(c)];
        a.extend(dims);
        a.extend([u(p.levels), n]);
        vd.run("vo_cs_soft", total, &mut a)?;
        for l in (0..p.levels).rev() {
            haar_level(vd, (xs, tmp), p.dims, l, true)?;
        }
    }
    let mut a = vec![Arg::P(xs), Arg::P(vd.at(lv.bad)), Arg::P(out)];
    a.extend([u(d), u(h), u(w)]);
    a.extend(dims);
    a.push(Arg::L(vd.n() as u64));
    vd.run("vo_cs_crop", vd.n(), &mut a)
}
