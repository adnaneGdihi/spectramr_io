//! The field and geometry axes (`degrade::volume::field_maps`) on the device, from the host's plan:
//! its per-axis tables go up, every voxel's field is made here (`volume_field_maps.cu`,
//! `volume_collagen.cu`) in the host's operation order, and peaks are exact float-bit atomics. So
//! the output is the host's bitwise, except `susceptibility`, whose two 3-D transforms are cuFFT's
//! (agreement to the FFT's rounding). `magic_angle`'s patch count depends on the image, so the
//! kernels read it from a device buffer; its support totals are summed in a fixed order, equal to
//! the host's for a 0/1 support.
//!
//! Scratch: two float32 per `(sample, voxel)` for `b0` and `susceptibility`, three for a warp, the
//! support and the patches for `magic_angle`; the gains and `concomitant_phase` need none.

use super::{Vd, bits};
use crate::backend::cuda::runtime::common::{aligned, u};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::field_maps::FieldPlan;
use crate::degrade::volume::field_maps::collagen::{CollagenPlan, MAX_PATCHES};
use crate::degrade::volume::field_maps::dipole::DipolePlan;
use crate::degrade::volume::field_maps::displace::DisplacePlan;
use crate::degrade::volume::field_maps::grids::{Poly, Upsampled, Waves};
use crate::kernels::math::axis::linspace_f32;

/// The threads of `vg_scan`'s block (`VG_T`).
const SCAN: u32 = 1024;

fn joined(parts: &[Vec<f32>]) -> Vec<u32> {
    parts.iter().flat_map(|v| bits(v)).collect()
}

fn poly_tables(p: &Poly) -> [Vec<u32>; 3] {
    let packed = |e: [u8; 3]| u32::from(e[0]) | u32::from(e[1]) << 2 | u32::from(e[2]) << 4;
    let mut terms: Vec<u32> = p.terms.iter().map(|t| packed(t.0)).collect();
    terms.extend(p.terms.iter().map(|t| t.1.to_bits()));
    [joined(&p.axes), bits(&p.coef), terms]
}

fn noise_tables(p: &Upsampled) -> [Vec<u32>; 2] {
    let taps = p.z.iter().chain(&p.y);
    let taps = taps.flat_map(|&(i, j, a, b)| [i as u32, j as u32, a.to_bits(), b.to_bits()]);
    [bits(&p.rows), taps.collect()]
}

fn wave_table(p: &Waves) -> Vec<u32> {
    let words = |v: f64| [v.to_bits() as u32, (v.to_bits() >> 32) as u32];
    p.tab
        .as_flattened()
        .iter()
        .flat_map(|&v| words(v))
        .collect()
}

/// The plan's tables in upload order.
pub(super) fn tables(p: &FieldPlan, dims: [usize; 3]) -> Vec<Vec<u32>> {
    match p {
        FieldPlan::B0(p) => poly_tables(&p.poly).to_vec(),
        FieldPlan::Dipole(p) => {
            let [rows, taps] = noise_tables(&p.chi);
            vec![rows, taps, joined(&p.k2)]
        }
        FieldPlan::Concomitant(p) => vec![[bits(&p.y2), bits(&p.x2)].concat()],
        FieldPlan::Bias(p) => vec![joined(&p.cos)],
        FieldPlan::Miscal(p) => vec![wave_table(&p.waves)],
        FieldPlan::Collagen(p) => vec![
            joined(&p.axes),
            bits(p.waves.as_flattened()),
            bits(&p.picks),
            bits(p.radii.as_flattened()),
            p.mask.as_deref().map_or(Vec::new(), bits),
        ],
        FieldPlan::Displace(p) => {
            let mut t = vec![joined(&dims.map(|n| linspace_f32(-1.0, 1.0, n)))];
            match p {
                DisplacePlan::Readout {
                    poly, mean, noise, ..
                } => {
                    t.extend(poly_tables(poly));
                    t.push(bits(mean));
                    t.extend(noise_tables(noise));
                }
                DisplacePlan::Waves { waves, .. } => t.push(wave_table(waves)),
                DisplacePlan::Poly { poly, .. } => t.extend(poly_tables(poly)),
            }
            t
        }
    }
}

/// The bytes of the plan's scratch regions, each 256-byte aligned, in order.
fn regions(p: &FieldPlan, [b, _, d, h, w]: [usize; 5]) -> Vec<usize> {
    let m = b * d * h * w;
    match p {
        FieldPlan::B0(_) | FieldPlan::Dipole(_) => vec![8 * m, 4 * b],
        FieldPlan::Displace(_) => vec![12 * m, 8 * b],
        FieldPlan::Collagen(_) => vec![
            4 * m,
            4 * b,
            4 * b,
            8 * b * d * h,
            4 * b,
            24 * b * MAX_PATCHES,
        ],
        FieldPlan::Concomitant(_) | FieldPlan::Bias(_) | FieldPlan::Miscal(_) => Vec::new(),
    }
}

/// `(scratch, cuFFT work)` bytes of the plan.
pub(super) fn bytes(p: &FieldPlan, shape: [usize; 5], ordinal: i32) -> Result<(usize, usize)> {
    let [b, _, d, h, w] = shape;
    let work = match p {
        FieldPlan::Dipole(_) => plan::work_bytes_at(ordinal, &[d, h, w], b, plan::Precision::C64)?,
        _ => 0,
    };
    let scratch = regions(p, shape).into_iter().map(aligned).sum();
    Ok((scratch, work))
}

/// The call on one `(sample, voxel)` grid.
struct Grid<'a> {
    vd: &'a Vd,
    /// The scratch regions of [`regions`].
    at: Vec<u64>,
    m: usize,
    io: [Arg; 2],
}

impl Grid<'_> {
    fn dims(&self) -> [Arg; 4] {
        let [_, _, d, h, w] = self.vd.shape;
        [u(d), u(h), u(w), Arg::L(self.m as u64)]
    }

    /// `name(head, D, H, W, total, tail)` per `(sample, voxel)`.
    fn run(&self, name: &str, head: Vec<Arg>, tail: &[Arg]) -> Result<()> {
        let mut a = head;
        a.extend(self.dims());
        a.extend_from_slice(tail);
        self.vd.run(name, self.m, &mut a)
    }

    /// `name(x, out, head, C, D, H, W, total)` per `(sample, voxel)`.
    fn factor(&self, name: &str, head: &[Arg]) -> Result<()> {
        let mut a = self.io.to_vec();
        a.extend_from_slice(head);
        a.push(u(self.vd.shape[1]));
        self.run(name, a, &[])
    }

    /// The polynomial of tables `t` into `out`, `comps` values of each `stride`.
    fn poly(&self, p: &Poly, t: &[u64], less: u64, stride: u32, out: u64) -> Result<()> {
        let head = vec![
            Arg::P(t[0]),
            Arg::P(t[1]),
            Arg::P(t[2]),
            u(p.terms.len()),
            u(p.comps),
            Arg::P(less),
            Arg::U(stride),
        ];
        self.run("vf_poly", head, &[Arg::P(out)])
    }

    fn noise(&self, p: &Upsampled, t: &[u64], (stride, slot): (u32, u32), out: u64) -> Result<()> {
        let head = vec![
            Arg::P(t[0]),
            Arg::P(t[1]),
            u(p.coarse[0]),
            u(p.coarse[1]),
            Arg::U(stride),
            Arg::U(slot),
        ];
        self.run("vf_noise", head, &[Arg::P(out)])
    }

    fn peak(&self, v: u64, [stride, slot, comps]: [u32; 3], peak: u64) -> Result<()> {
        let [b, _, d, h, w] = self.vd.shape;
        self.vd.l.zero(peak, 4 * b)?;
        let mut a = [
            Arg::P(v),
            Arg::U(stride),
            Arg::U(slot),
            Arg::U(comps),
            Arg::L((d * h * w) as u64),
            Arg::L(self.m as u64),
            Arg::P(peak),
        ];
        self.vd.run("vf_peak", self.m, &mut a)
    }
}

pub(super) fn run(vd: &Vd, p: &FieldPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, _, d, h, w] = vd.shape;
    let t = &vd.tabs;
    let mut at = vd.at(vd.r.tmp);
    let g = Grid {
        vd,
        at: regions(p, vd.shape)
            .into_iter()
            .map(|n| {
                let o = at;
                at += aligned(n) as u64;
                o
            })
            .collect(),
        m: b * d * h * w,
        io: [Arg::P(x), Arg::P(out)],
    };
    match p {
        FieldPlan::B0(p) => {
            let (v, peak) = (g.at[0], g.at[1]);
            g.poly(&p.poly, t, 0, 2, v)?;
            g.run("vf_grad", vec![Arg::P(v), Arg::U(p.through.into())], &[])?;
            g.peak(v, [2, 1, 1], peak)?;
            phase(&g, 0, (std::f32::consts::PI, p.k), p.slice)
        }
        FieldPlan::Dipole(p) => dipole(&g, p),
        FieldPlan::Concomitant(p) => {
            let mut a = g.io.to_vec();
            a.push(Arg::P(t[0]));
            a.extend(p.scale.map(Arg::F));
            a.extend([u(h), u(w), Arg::L(vd.n() as u64)]);
            vd.run("vf_maxwell", vd.n(), &mut a)
        }
        FieldPlan::Bias(p) => g.factor("vf_bias", &[Arg::P(t[0]), Arg::F(p.a), u(b)]),
        FieldPlan::Miscal(p) => {
            g.factor("vf_miscal", &[Arg::P(t[0]), u(p.waves.modes), Arg::F(p.a)])
        }
        FieldPlan::Collagen(p) => collagen(&g, p),
        FieldPlan::Displace(p) => displace(&g, p),
    }
}

/// The phase factor of the scratch field, `k` the phase's and the dropout's scales.
fn phase(g: &Grid, dipole: u32, k: (f32, f32), slice: Option<f32>) -> Result<()> {
    let head = [
        Arg::P(g.at[0]),
        Arg::P(g.at[1]),
        Arg::U(dipole),
        Arg::F(k.0),
        Arg::F(k.1),
        Arg::U(slice.is_some().into()),
        Arg::F(slice.unwrap_or(1.0)),
    ];
    g.factor("vf_phase", &head)
}

fn dipole(g: &Grid, p: &DipolePlan) -> Result<()> {
    let (vd, t, f) = (g.vd, &g.vd.tabs, g.at[0]);
    let [b, _, d, h, w] = vd.shape;
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    let fft = |inverse| plan::fftn(&vd.l, vd.ordinal, &[d, h, w], b, (f, f), work, inverse);
    g.noise(&p.chi, t, (2, 0), f)?;
    fft(false)?;
    let inv = (1.0 / (d * h * w) as f64) as f32;
    let head = vec![Arg::P(f), Arg::P(t[2]), u(p.along), Arg::F(inv)];
    g.run("vf_dipole", head, &[])?;
    fft(true)?;
    g.peak(f, [2, 0, 1], g.at[1])?;
    phase(g, 1, (p.phase, p.drop), p.slice)
}

fn displace(g: &Grid, p: &DisplacePlan) -> Result<()> {
    let (t, raw, peak) = (&g.vd.tabs, g.at[0], g.at[1]);
    let b = g.vd.shape[0];
    let (kind, k, target) = match p {
        DisplacePlan::Readout {
            poly,
            noise,
            gains,
            bw,
            ..
        } => {
            g.poly(poly, &t[1..], t[4], 3, raw)?;
            g.noise(noise, &t[5..], (3, 1), raw)?;
            g.peak(raw, [3, 0, 1], peak)?;
            g.peak(raw, [3, 1, 1], peak + 4 * b as u64)?;
            (0, [gains[0], gains[1], *bw], 0.0)
        }
        DisplacePlan::Waves {
            waves,
            target,
            voxel,
        } => {
            g.run(
                "vf_waves",
                vec![Arg::P(t[1]), u(waves.modes)],
                &[Arg::P(raw)],
            )?;
            g.peak(raw, [3, 0, 3], peak)?;
            (1, *voxel, *target)
        }
        DisplacePlan::Poly { poly, to_px } => {
            g.poly(poly, &t[1..], 0, 3, raw)?;
            (2, *to_px, 0.0)
        }
    };
    let mut head = vec![Arg::P(raw), Arg::P(peak), Arg::U(kind)];
    head.extend(k.map(Arg::F));
    head.extend([Arg::F(target), Arg::P(t[0]), u(b)]);
    g.factor("vf_warp", &head)
}

fn collagen(g: &Grid, p: &CollagenPlan) -> Result<()> {
    let vd = g.vd;
    let [b, c, d, h, w] = vd.shape;
    let [sup, peak, cnt, tot, np, pt] = g.at[..] else {
        unreachable!("regions lists six")
    };
    let [ax, wv, picks, radii, mask] = vd.tabs[..] else {
        unreachable!("tables lists five")
    };
    let (vol, m, rows) = (Arg::L((d * h * w) as u64), Arg::L(g.m as u64), d * h);
    vd.l.zero(peak, 4 * b)?;
    vd.l.zero(cnt, 4 * b)?;
    let mut a = [g.io[0], u(c), vol, m, Arg::P(sup), Arg::P(peak)];
    vd.run("vg_mag", g.m, &mut a)?;
    let mut a = [Arg::P(sup), Arg::P(peak), vol, m, Arg::P(cnt)];
    vd.run("vg_bits", g.m, &mut a)?;
    let (mask, per) = match &p.mask {
        Some(f) => (mask, u32::from(f.len() == g.m)),
        None => (0, 0),
    };
    let mut a = [Arg::P(sup), Arg::P(cnt), Arg::P(mask), Arg::U(per), vol, m];
    vd.run("vg_fill", g.m, &mut a)?;
    let mut a = [Arg::P(sup), u(w), Arg::L((b * rows) as u64), Arg::P(tot)];
    vd.run("vg_rows", b * rows, &mut a)?;
    let slots = u(MAX_PATCHES);
    let mut a = [
        Arg::P(tot),
        Arg::L(rows as u64),
        vol,
        Arg::D(p.cover),
        Arg::D(p.fov),
        Arg::D(p.patch),
        slots,
        Arg::P(np),
    ];
    vd.l.run("vg_scan", (b as u32, 1), SCAN, &mut a)?;
    let mut a = [tot, sup, picks, radii, np, ax].map(Arg::P).to_vec();
    a.extend([u(b), slots, u(d), u(h), u(w), Arg::P(pt)]);
    vd.run("vg_patch", b * MAX_PATCHES, &mut a)?;
    let mut head = [sup, pt, np, wv, ax].map(Arg::P).to_vec();
    head.extend(p.t2.map(Arg::F));
    head.push(slots);
    g.factor("vg_modulate", &head)
}
