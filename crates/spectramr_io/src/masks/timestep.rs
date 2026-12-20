//! Timestep-dependent masks: a [`Family`] resolved along a [`Schedule`], batched over `(t, draw)`.
//!
//! `KSpaceMaskGenerator.generate_batch_masks` (the fixed cascade) and
//! `KSpaceUndersamplingProcess._generate_batch_masks_dynamic` (training) call one accelerator per
//! item with that item's timestep; this is both in one batch. Item `b` is the family's mask at
//! `fraction(t_b)` for draw `index_b`; the draw is a function of `(seed, index)` only, so
//! two timesteps of one index nest as the owner's fixed-seed cascade does. Where the owner
//! re-draws per timestep (the uniform and variable-density ACS shrinks change a permutation's
//! length) this does too.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::rng::Stream;
use super::family::{Draws, Family};
use super::schedule::Schedule;
use super::traj_family::{fixed_core, validate_reachable};

/// A family whose `fraction` (and shrinking ACS width) follow `schedule`.
#[derive(Clone, Debug)]
pub struct Scheduled {
    pub family: Family,
    pub schedule: Schedule,
}

impl Scheduled {
    /// The family at timestep `t`: only the scheduled parameters change.
    pub fn at(&self, t: i64) -> Result<Family> {
        let s = &self.schedule;
        let fraction = s.fraction(t)?;
        Ok(match self.family.clone() {
            Family::RandomCartesian { core_fraction, .. } => Family::RandomCartesian {
                core_fraction,
                fraction,
            },
            Family::Linear { core_fraction, .. } => Family::Linear {
                core_fraction,
                fraction,
            },
            Family::Nested { core_fraction, .. } => Family::Nested {
                core_fraction,
                fraction,
            },
            Family::UniformCartesian {
                rows,
                center_fraction,
                ..
            } => Family::UniformCartesian {
                rows,
                center_fraction: s.center(t, center_fraction)?,
                fraction,
            },
            Family::VdCartesian1d {
                rows,
                center_fraction,
                density_power,
                ..
            } => Family::VdCartesian1d {
                rows,
                center_fraction,
                current_center_fraction: s.center(t, center_fraction)?,
                fraction,
                density_power,
            },
            Family::Vd2dGaussian {
                core_fraction,
                sigma_scaling,
                ..
            } => Family::Vd2dGaussian {
                core_fraction,
                fraction,
                sigma_scaling,
            },
            Family::VariableDensity {
                core_fraction,
                density_power,
                ..
            } => Family::VariableDensity {
                core_fraction,
                fraction,
                density_power,
            },
            Family::DensityNested {
                line_rows,
                core_fraction,
                density_power,
                ..
            } => Family::DensityNested {
                line_rows,
                core_fraction,
                fraction,
                density_power,
            },
            Family::Cava {
                center_fraction, ..
            } => Family::Cava {
                center_fraction,
                fraction,
            },
            Family::LowPass { .. } => Family::LowPass { fraction },
            Family::Trajectory {
                sweep,
                core_fraction,
                ..
            } => {
                validate_reachable(s, sweep.name())?;
                Family::Trajectory {
                    sweep,
                    core_fraction: fixed_core(s, core_fraction)?,
                    fraction,
                }
            }
            Family::PoissonDisk {
                center_fraction,
                min_radius,
                max_density,
                ..
            } => Family::PoissonDisk {
                center_fraction,
                fraction,
                min_radius,
                max_density,
            },
            Family::MultiMask {
                center_fraction, ..
            } => Family::MultiMask {
                rows: t % 2 == 0,
                center_fraction: s.center(t, center_fraction)?,
                fraction,
            },
            // Fixed acquisitions: partial Fourier reads `pf_fraction` and a learned pattern is its
            // file at every timestep, so the schedule only validates `t`.
            f @ (Family::PartialFourier { .. } | Family::LearnedPattern { .. }) => {
                s.progress(t)?;
                f
            }
        })
    }

    /// One plane: timestep `t`, draw `index` (or the owner's `given` draws).
    fn plane_into(
        &self,
        (h, w): (usize, usize),
        stream: &Stream,
        (t, index): (i64, u64),
        given: Option<&Draws>,
        out: &mut [u8],
    ) -> Result<()> {
        let f = self.at(t)?;
        match given {
            Some(d) => f.mask_into(h, w, d, out),
            None => f.mask_into(h, w, &f.draw(h, w, stream, index)?, out),
        }
    }

    /// `out` `(B, h, w)`: item `b` is the mask at `steps[b]` for draw `indices[b]`. `given` is
    /// one `Draws` for every item or one per item (the owner's recorded draws, for parity).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_into(
        &self,
        (h, w): (usize, usize),
        stream: &Stream,
        steps: &[i64],
        indices: &[u64],
        given: &[Draws],
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let plane = h * w;
        let b = steps.len();
        if plane == 0 || out.len() != b * plane || indices.len() != b {
            return Err(Error::Value(format!(
                "{} mask bins for {b} timesteps and {} draw indices of {h}x{w} planes",
                out.len(),
                indices.len()
            )));
        }
        if ![0, 1, b].contains(&given.len()) {
            return Err(Error::Value(format!(
                "{} injected draws for a batch of {b}",
                given.len()
            )));
        }
        let pick = |k: usize| match given.len() {
            0 => None,
            1 => Some(&given[0]),
            _ => Some(&given[k]),
        };
        scoped_par::try_for_each_run(out, plane, threads, |start, run| -> Result<()> {
            for (k, m) in run.chunks_exact_mut(plane).enumerate() {
                let i = start + k;
                self.plane_into((h, w), stream, (steps[i], indices[i]), pick(i), m)?;
            }
            Ok(())
        })
    }

    /// `out` `(T, h, w)`: the fixed-seed cascade of draw `index`, every timestep of the
    /// schedule. With `nested = Some(tol)` it is intersected cumulatively (`first_drop > t`,
    /// the owner's `enforce_nested`) and a rung that keeps less than `tol` of its raw draw
    /// raises, as the owner's does.
    pub fn cascade_into(
        &self,
        (h, w): (usize, usize),
        stream: &Stream,
        index: u64,
        nested: Option<f64>,
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let n = self.schedule.num_timesteps;
        let plane = h * w;
        if plane == 0 || out.len() != n * plane {
            return Err(Error::Value(format!(
                "{} mask bins for a {n}-step cascade of {h}x{w} planes",
                out.len()
            )));
        }
        scoped_par::try_for_each_run(out, plane, threads, |start, run| -> Result<()> {
            for (k, m) in run.chunks_exact_mut(plane).enumerate() {
                self.plane_into((h, w), stream, ((start + k) as i64, index), None, m)?;
            }
            Ok(())
        })?;
        let Some(tol) = nested else { return Ok(()) };
        let mut shortfalls = Vec::new();
        let count = |m: &[u8]| m.iter().filter(|&&v| v != 0).count();
        for t in 0..n {
            let (done, rest) = out.split_at_mut(t * plane);
            let cur = &mut rest[..plane];
            let raw = count(cur);
            if let Some(prev) = done.chunks_exact(plane).next_back() {
                cur.iter_mut().zip(prev).for_each(|(c, &p)| *c &= p);
            }
            let kept = count(cur);
            if (kept as f64 / plane as f64) < tol * (raw as f64 / plane as f64) {
                shortfalls.push(format!(
                    "t={t}: nesting kept {:.4} of k-space where the family's own draw kept {:.4}",
                    kept as f64 / plane as f64,
                    raw as f64 / plane as f64
                ));
            }
        }
        if shortfalls.is_empty() {
            return Ok(());
        }
        let more = if shortfalls.len() > 5 { " ..." } else { "" };
        Err(Error::Value(format!(
            "enforce_nested collapsed the cascade below nested_tolerance={tol} of its own raw \
             draw. Offending timesteps: {}{more}",
            shortfalls[..shortfalls.len().min(5)].join("; ")
        )))
    }
}
