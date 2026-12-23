//! The 3-D k-space mask and window axes (`volume::kspace`) on the device: a forward cuFFT, one
//! multiply in FFT order, the inverse, `iq_ghost` in the image. The centring shifts cancel around
//! a diagonal factor, so line tables are uploaded ifftshifted, the other kernels read their tables
//! at `(i + n / 2) % n`, and `1 / N` folds into the factor. `vd_undersamp`'s uniforms are
//! generated here from the host's counters.

use super::{Vd, bits, complex_bits};
use crate::backend::cuda::degrade::kart::peak_pass;
use crate::backend::cuda::degrade::kplan::native_only;
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::kspace::KspacePlan;

/// `[samples, D H]` factors in FFT order (`ifftshift` over D and H), `f` applied to each.
pub(super) fn unshifted<T: Copy>(m: &[T], [d, h]: [usize; 2], f: impl Fn(T) -> T) -> Vec<T> {
    let f = &f;
    m.chunks(d * h)
        .flat_map(|s| {
            (0..d * h).map(move |r| f(s[((r / h + d / 2) % d) * h + (r % h + h / 2) % h]))
        })
        .collect()
}

/// The plan's tables in upload order.
pub(super) fn tables(p: &KspacePlan, [d, h, w]: [usize; 3]) -> Vec<Vec<u32>> {
    let g = (1.0 / (d * h * w) as f64) as f32;
    match p {
        KspacePlan::Lines { mask, .. } => vec![bits(&unshifted(mask, [d, h], |m| m * g))],
        KspacePlan::Phase(m) => vec![complex_bits(&unshifted(m, [d, h], |z| z * g))],
        KspacePlan::Separable { axes, .. } | KspacePlan::Radial { squares: axes, .. } => {
            axes.iter().map(|a| bits(a)).collect()
        }
        KspacePlan::Bernoulli { thr, index, .. } => {
            let mut t = vec![bits(thr)];
            t.extend(index.iter().cloned());
            t
        }
    }
}

pub(super) fn run(vd: &Vd, p: &KspacePlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let n = vd.n();
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    let fft = |src: u64, inverse: bool| {
        plan::fftn(
            &vd.l,
            vd.ordinal,
            &[d, h, w],
            b * c,
            (src, out),
            work,
            inverse,
        )
    };
    let g = (1.0 / (d * h * w) as f64) as f32;
    fft(x, false)?;
    let t = &vd.tabs;
    match p {
        &KspacePlan::Lines { samples, .. } => {
            let per_sample = samples == b && b > 1;
            mul(vd, (out, out), t[0], (d * h, w), (false, per_sample, false))?;
        }
        KspacePlan::Phase(_) => mul(vd, (out, out), t[0], (d * h, w), (false, b > 1, true))?,
        &KspacePlan::Separable { a, .. } => {
            let mut args = window_args(vd, out);
            args.extend([Arg::F(a), Arg::F(g), Arg::L(n as u64)]);
            vd.run("vo_ksep", n, &mut args)?;
        }
        &KspacePlan::Radial { root3, t: cut, .. } => {
            let mut args = window_args(vd, out);
            args.extend([Arg::F(root3), Arg::F(cut), Arg::F(g), Arg::L(n as u64)]);
            vd.run("vo_kradial", n, &mut args)?;
        }
        &KspacePlan::Bernoulli { draws, .. } => {
            let Some((seed, stride, off)) = draws else {
                return Err(native_only());
            };
            let mut args = window_args(vd, out);
            args.extend([
                Arg::P(t[3]),
                u(c),
                Arg::L(stride),
                Arg::L(off),
                Arg::L(seed),
                Arg::F(g),
                Arg::L(n as u64),
            ]);
            vd.run("vo_kkeep", n, &mut args)?;
        }
    }
    fft(out, true)
}

/// The general multiply `kp_mul` in its image mode (no shift, no scale): `dst = src * t` over
/// `lines x w` planes, `t` per point or per line, one table or one per sample, real or complex.
pub(super) fn mul(
    vd: &Vd,
    (src, dst): (u64, u64),
    t: u64,
    (lines, w): (usize, usize),
    (point, per_sample, complex): (bool, bool, bool),
) -> Result<()> {
    let n = vd.n();
    let c = vd.shape[1];
    let mut a = [
        Arg::P(src),
        Arg::P(dst),
        Arg::P(t),
        u(lines),
        u(w),
        Arg::L(n as u64),
        u(usize::from(point)),
        Arg::U(per_sample.into()),
        u(c),
        u(usize::from(complex)),
        Arg::U(1),
        Arg::F(1.0),
        Arg::F(0.0),
        Arg::L(0),
        Arg::L(0),
        u(0),
        u(0),
        u(0),
        u(0),
    ];
    vd.run("kp_mul", n, &mut a)
}

/// `k`, the three per-axis tables and `(D, H, W)`: the head of the window kernels' arguments.
fn window_args(vd: &Vd, k: u64) -> Vec<Arg> {
    let [_, _, d, h, w] = vd.shape;
    let t = &vd.tabs;
    vec![
        Arg::P(k),
        Arg::P(t[0]),
        Arg::P(t[1]),
        Arg::P(t[2]),
        u(d),
        u(h),
        u(w),
    ]
}

/// The mirror ghost, the per-sample peak `|y|` and the centre DC.
pub(super) fn ghost(vd: &Vd, (dc, iq): (f32, f32), (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let n = vd.n();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        u(d),
        u(h),
        u(w),
        Arg::F(iq),
        Arg::L(n as u64),
    ];
    vd.run("vo_mirror", n, &mut a)?;
    let (part, peak) = (vd.at(vd.r.part), vd.at(vd.r.peak));
    // Mode 1 is |z|; the plane extents and FFT scale are unused on the image.
    peak_pass(
        &vd.l,
        (out, part, peak),
        (b, n / b),
        ((h, w), 1.0, 1, false),
        (0.0, 1.0, false),
    )?;
    let centre = (d / 2) * h * w + (h / 2) * w + w / 2;
    let mut a = [
        Arg::P(out),
        Arg::P(peak),
        u(b * c),
        u(c),
        Arg::L((d * h * w) as u64),
        Arg::L(centre as u64),
        Arg::F(dc),
    ];
    vd.run("vo_centre", b * c, &mut a)
}
