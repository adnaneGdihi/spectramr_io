//! The analytic 4D-flow phantom (`infrastructure/physics/signal_models/flow_phantom.py`): tilted
//! tubes of pulsatile Poiseuille flow through textured static tissue, a polynomial background
//! phase (`flow_background.polynomial_basis`) and smooth complex coil maps, every field a closed
//! form of position, so one readout slice is evaluated alone.
//!
//! `Phantom::of` maps the owner's draws to its parameters (`draw_flow_phantom`): `uniform` is the
//! owner's `torch.rand` values in call order (vessel angle, tilt, azimuth, radius, peak, each
//! `[V]`; texture `[4, 3]` then `[4, 1]`; coil readout offset and phase, each `[C]`), `normal`
//! its `torch.randn` values (background `[3, M]`, common phase `[M]`). `slice` is
//! `phantom_slice`. All arithmetic is float32 in the owner's operation order (torch evaluates a
//! Python-float scalar in float32; `2 * pi * unit @ texture` scales before the product).
//! Differences: libm `cos`/`sin`/`exp` where torch uses SLEEF, and plain sums where torch's
//! `einsum`/`matmul` call sgemm, each up to an ulp or two (`gen_flow_golden.py` measures them).

use super::super::masks::traj::linspace_f32;
use num_complex::Complex;
use std::f64::consts::PI;

/// `FlowPhantomSpec`: the grid and physics every subject shares.
#[derive(Clone, Debug)]
pub struct Spec {
    pub grid: [usize; 3],
    pub voxel: [f64; 3],
    pub frames: usize,
    pub coils: usize,
    pub vessels: usize,
    pub peak_velocity: f64,
    pub background_order: usize,
    pub background_amplitude: f64,
}

impl Spec {
    /// `_extent`: `n * h` per axis in float64, held as float32.
    pub fn extent(&self) -> [f32; 3] {
        std::array::from_fn(|a| (self.grid[a] as f64 * self.voxel[a]) as f32)
    }

    /// The exponent triples of total degree `<= order`, in `itertools.product` order.
    pub fn terms(&self) -> Vec<[usize; 3]> {
        let o = self.background_order;
        let mut out = Vec::new();
        for a in 0..=o {
            for b in 0..=o {
                for c in 0..=o {
                    if a + b + c <= o {
                        out.push([a, b, c]);
                    }
                }
            }
        }
        out
    }

    /// How many uniforms and normals one phantom draws.
    pub fn draws(&self) -> (usize, usize) {
        (
            5 * self.vessels + 16 + 2 * self.coils,
            4 * self.terms().len(),
        )
    }
}

/// `FlowPhantom`: one subject's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Phantom {
    pub centres: Vec<[f32; 3]>,
    pub directions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub peaks: Vec<f32>,
    pub waveform: Vec<f32>,
    pub texture: Vec<[f32; 4]>,
    pub background: Vec<f32>,
    pub common: Vec<f32>,
    pub coil_centres: Vec<[f32; 3]>,
    pub coil_phase: Vec<f32>,
}

/// `low + (high - low) * u` with the two Python floats held as float32.
fn scaled(u: &[f32], low: f64, high: f64) -> Vec<f32> {
    let (lo, span) = (low as f32, (high - low) as f32);
    u.iter().map(|&x| lo + span * x).collect()
}

impl Phantom {
    /// `draw_flow_phantom` given the owner's draws (`Spec::draws` of each, in call order).
    pub fn of(spec: &Spec, uniform: &[f32], normal: &[f32]) -> Phantom {
        let (v, c, m) = (spec.vessels, spec.coils, spec.terms().len());
        let mut used = 0;
        let mut take = |n: usize| -> Vec<f32> {
            used += n;
            uniform[used - n..used].to_vec()
        };
        let ext = spec.extent();
        let step = (2.0 * PI / v as f64) as f32;
        let angle: Vec<f32> = (0..v)
            .zip(scaled(&take(v), -0.3, 0.3))
            .map(|(i, j)| i as f32 * step + j)
            .collect();
        let r0 = 0.25f32 * ext[1].min(ext[2]);
        let tilt = scaled(&take(v), 0.0, 15f64.to_radians());
        let azimuth = scaled(&take(v), 0.0, 2.0 * PI);
        let min_voxel = spec.voxel[1].min(spec.voxel[2]) as f32;
        let ring = 0.6f32 * ext[1].max(ext[2]);
        let coil_step = (2.0 * PI / c.max(1) as f64) as f32;
        let radii = scaled(&take(v), 2.5, 4.0)
            .iter()
            .map(|&x| min_voxel * x)
            .collect();
        let peak = spec.peak_velocity as f32;
        let peaks = scaled(&take(v), 0.6, 1.0)
            .iter()
            .map(|&x| peak * x)
            .collect();
        let (tex, phase) = (scaled(&take(12), -3.0, 3.0), scaled(&take(4), 0.0, 6.3));
        let coil_x = scaled(&take(c), -0.3, 0.3);
        let coil_phase = scaled(&take(c), 0.0, 2.0 * PI);
        let amp = spec.background_amplitude as f32;
        let (pi32, mf) = (PI as f32, m as f32);
        Phantom {
            centres: angle
                .iter()
                .map(|a| [0.0, r0 * a.cos(), r0 * a.sin()])
                .collect(),
            directions: tilt
                .iter()
                .zip(&azimuth)
                .map(|(t, a)| [t.cos(), t.sin() * a.cos(), t.sin() * a.sin()])
                .collect(),
            radii,
            peaks,
            waveform: (0..spec.frames)
                .map(|t| {
                    let d = (t as f32 / spec.frames as f32 - 0.2f32) / 0.1f32;
                    0.15f32 + 0.85f32 * (-(d * d)).exp()
                })
                .collect(),
            texture: (0..4)
                .map(|k| [tex[3 * k], tex[3 * k + 1], tex[3 * k + 2], phase[k]])
                .collect(),
            background: normal[..3 * m].iter().map(|&z| amp * z).collect(),
            common: normal[3 * m..4 * m]
                .iter()
                .map(|&z| pi32 * z / mf)
                .collect(),
            coil_centres: (0..c)
                .map(|i| {
                    let a = i as f32 * coil_step;
                    [coil_x[i] * ext[0], ring * a.cos(), ring * a.sin()]
                })
                .collect(),
            coil_phase,
        }
    }
}

/// `phantom_slice` of readout slice `x`, every field over `(Y, Z)` row-major.
pub struct Fields {
    /// `[3, T, Y, Z]` m/s.
    pub velocity: Vec<f32>,
    pub magnitude: Vec<f32>,
    pub lumen: Vec<bool>,
    pub body: Vec<bool>,
    /// `[3, Y, Z]` rad, one plane per encoded direction.
    pub background: Vec<f32>,
    pub common: Vec<f32>,
    /// `[C, Y, Z]`, unit root-sum-of-squares.
    pub coil_maps: Vec<Complex<f32>>,
}

fn pow_int(g: f32, e: usize) -> f32 {
    match e {
        0 => 1.0,
        1 => g,
        2 => g * g,
        _ => (1..e).fold(g, |acc, _| acc * g),
    }
}

/// `phantom_slice(spec, phantom, x)`.
pub fn slice(spec: &Spec, ph: &Phantom, x: usize) -> Fields {
    let [nx, ny, nz] = spec.grid;
    let (t, c, v) = (spec.frames, spec.coils, ph.radii.len());
    let ext = spec.extent();
    let centred = |a: usize, i: usize| {
        (i as f32 - ((spec.grid[a] - 1) as f64 / 2.0) as f32) * spec.voxel[a] as f32
    };
    let lin = [
        linspace_f32(-1.0, 1.0, nx),
        linspace_f32(-1.0, 1.0, ny),
        linspace_f32(-1.0, 1.0, nz),
    ];
    let terms = spec.terms();
    let m = terms.len();
    let (n, c42) = (ny * nz, (0.42f64 * 0.42) as f32);
    let two_pi = (2.0 * PI) as f32;
    let width = 0.7f32 * ext[0].max(ext[1]).max(ext[2]);
    let denom = 2.0f32 * (width * width);
    let mut f = Fields {
        velocity: vec![0.0; 3 * t * n],
        magnitude: vec![0.0; n],
        lumen: vec![false; n],
        body: vec![false; n],
        background: vec![0.0; 3 * n],
        common: vec![0.0; n],
        coil_maps: vec![Complex::new(0.0, 0.0); c * n],
    };
    let mut raw = vec![Complex::new(0.0f32, 0.0); c];
    for y in 0..ny {
        for z in 0..nz {
            let (p, at) = ([centred(0, x), centred(1, y), centred(2, z)], y * nz + z);
            let mut speed = vec![0.0f32; v];
            for k in 0..v {
                let (o, d) = (ph.centres[k], ph.directions[k]);
                let rel = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
                let along = rel[0] * d[0] + rel[1] * d[1] + rel[2] * d[2];
                let q: [f32; 3] = std::array::from_fn(|i| rel[i] - along * d[i]);
                let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                let profile = (1.0f32 - r2 / (ph.radii[k] * ph.radii[k])).max(0.0);
                f.lumen[at] |= profile > 0.0;
                speed[k] = ph.peaks[k] * profile;
            }
            for i in 0..3 {
                let s = (0..v).fold(0.0f32, |acc, k| acc + speed[k] * ph.directions[k][i]);
                for (tt, w) in ph.waveform.iter().enumerate() {
                    f.velocity[(i * t + tt) * n + at] = s * w;
                }
            }
            let unit: [f32; 3] = std::array::from_fn(|a| p[a] / ext[a]);
            f.body[at] = unit.iter().fold(0.0f32, |acc, u| acc + u * u / c42) <= 1.0;
            let scaled: [f32; 3] = std::array::from_fn(|a| two_pi * unit[a]);
            let tex = ph.texture.iter().fold(0.0f32, |acc, k| {
                let dot = scaled[0] * k[0] + scaled[1] * k[1] + scaled[2] * k[2];
                acc + (dot + k[3]).cos()
            });
            let tissue = 0.5f32 * (1.0f32 + 0.15f32 * tex);
            f.magnitude[at] = if f.lumen[at] {
                1.0
            } else {
                tissue * f32::from(u8::from(f.body[at]))
            };
            let basis: Vec<f32> = terms
                .iter()
                .map(|e| {
                    pow_int(lin[0][x], e[0]) * pow_int(lin[1][y], e[1]) * pow_int(lin[2][z], e[2])
                })
                .collect();
            for d in 0..3 {
                f.background[d * n + at] =
                    (0..m).fold(0.0f32, |acc, j| acc + basis[j] * ph.background[d * m + j]);
            }
            f.common[at] = (0..m).fold(0.0f32, |acc, j| acc + basis[j] * ph.common[j]);
            let mut rss = 0.0f32;
            for (k, r) in raw.iter_mut().enumerate() {
                let cc = ph.coil_centres[k];
                let d2 = (0..3).fold(0.0f32, |acc, a| acc + (p[a] - cc[a]) * (p[a] - cc[a]));
                let e = (-d2 / denom).exp();
                let ang = ph.coil_phase[k] + 0.5f32 * unit[1] - 0.3f32 * unit[2];
                *r = Complex::new(e * ang.cos(), e * ang.sin());
                let a = r.re.hypot(r.im);
                rss += a * a;
            }
            let rss = rss.sqrt();
            for (k, r) in raw.iter().enumerate() {
                f.coil_maps[k * n + at] = Complex::new(r.re / rss, r.im / rss);
            }
        }
    }
    f
}
