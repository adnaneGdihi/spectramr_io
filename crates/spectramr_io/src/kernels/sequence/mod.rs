//! Any played sequence through tissue maps, by an extended phase graph whose states carry
//! `(kx, ky, kz, tau)`: the gradient moment and the net dephasing time. For a cell at `r`
//!
//! ```text
//! M+(r) = sum_K F_K exp(-2 pi i (K.r + f tau)) exp(-|tau| / T2')
//! s_c(t) = sum_r C_c(r) sum_K F_K(r, t) exp(-2 pi i (K(t).r + f tau(t))) W(K(t))
//! ```
//!
//! RF pulses mix `F_K`, `conj F_-K` and `Z_K` with the B1-scaled flip angle. `W` is the response
//! of a cell: 1 inside the band the cell grid resolves and 0 outside, times `sinc(kz slice)` for
//! a slice of uniform excitation. Cells turn with the object, so it is that of the wavevector in
//! the object, earlier poses included ([`turned`]). A concomitant field is not linear in `r`: its
//! phase is multiplied into the `F_K` of each cell. Scaling and positions: `kernels/scanner_twin`.
//!
//! States whose largest amplitude over the [`graph::REFERENCES`] falls below `min_amplitude` are
//! dropped. Gradient delay and eddy currents are in the program (`pulseq::Gradients`), rigid motion
//! in [`Poses`] and a slice profile in the caller's stack of layers. A pulse is one rotation by its
//! flip angle, or that of [`Spins`] in every cell. Not modelled: relaxation during a pulse, exchange (`kernels/saturation`), perfusion, anisotropic diffusion, flow.

mod amps;
mod field;
mod graph;
mod lanes;
mod layers;
mod live;
mod places;
mod pose;
mod propagate;
mod reach;
mod readout;
#[cfg(test)]
mod readout_by_cell;
mod readout_lanes;
mod spins;
#[cfg(test)]
mod tests;
mod tissue;
mod turned;
pub use field::{B0Axis, concomitant_hz};
pub use graph::{Graph, Route, SAME_K, Seen, graph, graph_layers, graph_merging};
pub use layers::{Layer, combinable, play_layers};
pub use pose::{Pose, Poses, Turns};
pub use reach::Reach;
pub use spins::Spins;
pub use tissue::{Coherence, Table, Tissues, tabulate};
pub use turned::turned;

use super::scanner_twin::{Object, check, check_spread, dephased, position};
use crate::core::error::{Error, Result, positive};
use crate::core::scoped_par;
use crate::pulseq::Program;
use crate::rng::Stream;
use num_complex::Complex;

type C32 = Complex<f32>;
type C64 = Complex<f64>;

/// Cells one work unit holds, in whole rows.
const UNIT_CELLS: usize = 2048;

/// The object grid, the image matrix it is sampled for and the static field.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// `(ny os, nx os)`.
    pub cells: (usize, usize),
    pub matrix: (usize, usize),
    pub fov_mm: (f64, f64),
    pub slice_mm: f64,
    pub field_t: f64,
    /// Position of the slice along z from the isocentre.
    pub offset_mm: f64,
    /// Direction of the static field; `None` leaves the concomitant fields out.
    pub concomitant: Option<B0Axis>,
    /// Above 0 the states stand for two layers this far on both sides of `offset_mm`, which share
    /// them because their flip angles agree.
    pub mirror_mm: f64,
}

impl Grid {
    pub fn check(&self) -> Result<()> {
        for (n, v) in [
            ("fov_mm[0]", self.fov_mm.0),
            ("fov_mm[1]", self.fov_mm.1),
            ("slice_mm", self.slice_mm),
            ("field_t", self.field_t),
        ] {
            positive(n, v)?;
        }
        let ((h, w), (ny, nx)) = (self.cells, self.matrix);
        if ny == 0 || nx == 0 || h % ny != 0 || w % nx != 0 || h / ny != w / nx {
            return Err(Error::Value(format!(
                "play: the object grid {h} x {w} is not the matrix {ny} x {nx} times one oversampling"
            )));
        }
        if !self.offset_mm.is_finite() {
            return Err(Error::Value("play: slice offset must be finite".into()));
        }
        if !(self.mirror_mm >= 0.0 && self.mirror_mm.is_finite())
            || (self.mirror_mm > 0.0 && self.concomitant.is_some())
        {
            let wrong =
                "play: mirrored layers need a distance of 0 or more and no concomitant field";
            return Err(Error::Value(wrong.into()));
        }
        Ok(())
    }

    fn os(&self) -> f64 {
        (self.cells.0 / self.matrix.0) as f64
    }

    /// `(x, y, z)` of cell `(y, x)` in metres; pixel `n / 2` is centred at 0.
    fn position(&self, y: usize, x: usize) -> [f64; 3] {
        let os = self.cells.0 / self.matrix.0;
        let at = |j: usize, n: usize, fov: f64| position(j, n, os) * fov * 1e-3;
        [
            at(x, self.matrix.1, self.fov_mm.1),
            at(y, self.matrix.0, self.fov_mm.0),
            self.offset_mm * 1e-3,
        ]
    }

    pub(crate) fn scale(&self) -> f64 {
        1.0 / (self.os() * self.os() * ((self.matrix.0 * self.matrix.1) as f64).sqrt())
    }

    /// Weight of a coherence at `k` (cycles/m, in the object's frame) in the signal of a cell.
    pub(crate) fn response(&self, k: [f64; 3]) -> f64 {
        let half = |n: usize, fov: f64| 0.5 * n as f64 / (fov * 1e-3) * (1.0 + 1e-9);
        if k[0].abs() > half(self.cells.1, self.fov_mm.1)
            || k[1].abs() > half(self.cells.0, self.fov_mm.0)
        {
            return 0.0;
        }
        let x = std::f64::consts::PI * k[2] * self.slice_mm * 1e-3;
        if x.abs() < 1e-9 { 1.0 } else { x.sin() / x }
    }
}

/// The noise-free samples `(coil, sample)`, every readout in play order. `t2_prime_ms` adds
/// reversible dephasing; without it `T2* = T2` apart from the maps' off-resonance and, when
/// `object.spread` gives it, the dephasing across a voxel.
pub fn play(
    p: &Program,
    graph: &Graph,
    grid: &Grid,
    object: &Object<'_>,
    t2_prime_ms: Option<&[f32]>,
    coils: &[C32],
    threads: usize,
) -> Result<Vec<C32>> {
    play_posed(
        p,
        graph,
        grid,
        &Poses::default(),
        object,
        t2_prime_ms,
        None,
        coils,
        threads,
    )
}

/// [`play`] of an object that moves. `object.b0_hz`, `object.b1` and `coils` then hold the fields
/// seen by the object's cells, one block per pose of `poses`. `warp` `(pose, 9, cell)` is a
/// nonlinear gradient: the displacement (m) of the position each cell is encoded at, then the
/// entries `[xx, yy, zz, 2xy, 2xz, 2yz]` of `J J^T` that weigh the b tensor.
#[allow(clippy::too_many_arguments)]
pub fn play_posed(
    p: &Program,
    graph: &Graph,
    grid: &Grid,
    poses: &Poses,
    object: &Object<'_>,
    t2_prime_ms: Option<&[f32]>,
    warp: Option<&[f32]>,
    coils: &[C32],
    threads: usize,
) -> Result<Vec<C32>> {
    play_spins(
        p,
        graph,
        grid,
        poses,
        object,
        t2_prime_ms,
        warp,
        coils,
        None,
        threads,
    )
}

/// [`play_posed`] with the pulses' own rotations, when `spins` gives them.
#[allow(clippy::too_many_arguments)]
pub fn play_spins(
    p: &Program,
    graph: &Graph,
    grid: &Grid,
    poses: &Poses,
    object: &Object<'_>,
    t2_prime_ms: Option<&[f32]>,
    warp: Option<&[f32]>,
    coils: &[C32],
    spins: Option<&Spins<'_>>,
    threads: usize,
) -> Result<Vec<C32>> {
    poses.check(p)?;
    if let Some(s) = spins {
        s.check(p, grid.cells.0 * grid.cells.1)?;
    }
    let count = poses.count();
    let (h, w) = grid.cells;
    let cells = h * w;
    let maps = [
        object.t1_ms,
        object.t2_ms,
        object.pd,
        object.adc,
        object.ppm,
    ];
    if maps.iter().any(|m| m.len() != cells)
        || [object.b0_hz, object.b1]
            .iter()
            .any(|m| m.len() != count * cells)
        || t2_prime_ms.is_some_and(|m| m.len() != cells)
        || warp.is_some_and(|m| m.len() != count * 9 * cells)
    {
        return Err(Error::Value(format!(
            "play: every map must hold {cells} cells"
        )));
    }
    check_spread(object.spread, cells)?;
    if warp.is_some_and(|m| m.iter().any(|v| !v.is_finite())) {
        return Err(Error::Value(
            "play: the gradient nonlinearity is not finite".into(),
        ));
    }
    if coils.is_empty() || !coils.len().is_multiple_of(count * cells) {
        return Err(Error::Value("play: coil maps must be (coil, y, x)".into()));
    }
    if let Some(i) = t2_prime_ms.and_then(|m| m.iter().position(|v| v.is_nan() || *v <= 0.0)) {
        return Err(Error::Value(format!(
            "play: t2_prime_ms of cell {i} is not positive"
        )));
    }
    let nc = coils.len() / (count * cells);
    let n = p.samples();
    let rows = UNIT_CELLS.div_ceil(w).max(1);
    let units: Vec<usize> = (0..h).step_by(rows).collect();
    // One partial sum per unit, added in order, so the result does not depend on `threads`.
    let mut partial = vec![C32::new(0.0, 0.0); units.len() * nc * n];
    scoped_par::try_for_each_run(
        &mut partial,
        (nc * n).max(1),
        threads,
        |first, run| -> Result<()> {
            let mut phases = readout::PhasesX::default();
            for (u, out) in run.chunks_mut((nc * n).max(1)).enumerate() {
                let y0 = units[first + u];
                let rows = y0..(y0 + rows).min(h);
                let mut b = propagate::Block::new(grid, poses, object, t2_prime_ms, warp, rows)?;
                if !b.is_empty() {
                    let mut steps = readout::Steps::default();
                    b.run(p, graph, grid, spins, |block, i, phase| {
                        let kept = (&mut phases, &mut steps);
                        readout::add(p, graph, grid, block, i, phase, coils, kept, out);
                    });
                }
            }
            Ok(())
        },
    )?;
    let mut out = vec![C64::new(0.0, 0.0); nc * n];
    for part in partial.chunks((nc * n).max(1)) {
        for (o, v) in out.iter_mut().zip(part) {
            *o += C64::new(f64::from(v.re), f64::from(v.im));
        }
    }
    let scale = grid.scale();
    Ok(out
        .iter()
        .map(|v| C32::new((v.re * scale) as f32, (v.im * scale) as f32))
        .collect())
}

/// Adds `N(0, std^2)` to both parts of every sample; `std[r]` is that of readout `r`. A draw is
/// addressed by `(sample, coil)`, so it does not depend on `threads`.
pub fn add_noise(
    p: &Program,
    out: &mut [C32],
    std: &[f64],
    seed: u64,
    threads: usize,
) -> Result<()> {
    let per: Vec<f32> = p
        .readouts
        .iter()
        .zip(std)
        .flat_map(|(r, s)| std::iter::repeat_n(*s as f32, r.t_s.len()))
        .collect();
    if per.len() != p.samples() {
        return Err(Error::Value("play: one noise level per readout".into()));
    }
    add_sample_noise(out, &per, seed, threads)
}

/// [`add_noise`] of `out` `(coil, sample)` with one level per sample.
pub fn add_sample_noise(out: &mut [C32], per: &[f32], seed: u64, threads: usize) -> Result<()> {
    let n = per.len();
    if n == 0 || !out.len().is_multiple_of(n) {
        return Err(Error::Value("play: samples and noise levels differ".into()));
    }
    let nc = out.len() / n;
    let stream = Stream::from_owner_seed(seed);
    scoped_par::try_for_each_run(out, n, threads.min(nc), |first, run| -> Result<()> {
        let mut z = vec![0f32; 2 * n];
        for (c, coil) in run.chunks_mut(n).enumerate() {
            stream.fill_normal_f32(2 * ((first + c) * n) as u64, &mut z)?;
            for ((v, z), s) in coil.iter_mut().zip(z.as_chunks::<2>().0).zip(per) {
                v.re += s * z[0];
                v.im += s * z[1];
            }
        }
        Ok(())
    })
}

/// The occupied cells of rows `rows`, checked.
fn occupied(o: &Object<'_>, w: usize, rows: std::ops::Range<usize>) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for i in rows.start * w..rows.end * w {
        if check(o, i)? {
            out.push(i);
        }
    }
    Ok(out)
}
