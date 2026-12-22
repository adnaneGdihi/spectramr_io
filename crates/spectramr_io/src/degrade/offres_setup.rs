//! The trajectory-only half of D59 ([`super::offres`]): the golden-angle [`Plan`], its ramp DCF
//! and the on-resonance gain `g` at the centre depend on `(H, W, samples_per_spoke, n_spokes)`
//! alone, so each golden one is built once per process per geometry and shared by later calls. A cached
//! setup is the one a fresh build makes (the taps and the gain probe do not depend on the thread
//! count), so the output is bitwise the same. At most [`KEEP`] geometries are held, the oldest
//! dropped first. Peak memory per held geometry: the plan (`Plan::bytes`) and the DCF `4 M`.

use super::super::core::error::Result;
use super::super::kernels::nufft::{Geometry, Plan, adjoint_into, forward_into};
use super::super::masks::traj::{Trajectory, golden_angle_radial, ramp_dcf};
use super::C32;
use std::sync::{Arc, Mutex, OnceLock};

/// Geometries held at once: a loader serves one slice size, two covers a mixed batch stream.
const KEEP: usize = 2;

pub(crate) struct Setup {
    pub plan: Plan,
    pub dcf: Vec<f32>,
    pub gain: f32,
}

type Key = (usize, usize, usize, usize);
type Cache = Mutex<Vec<(Key, Arc<Setup>)>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn build((h, w, sps, spokes): Key, threads: usize) -> Result<Setup> {
    build_on(h, w, &golden_angle_radial(sps, spokes), spokes, threads)
}

/// The setup of a given trajectory of `spokes` spokes (not cached: it depends on its values).
pub(crate) fn build_on(
    h: usize,
    w: usize,
    traj: &Trajectory,
    spokes: usize,
    threads: usize,
) -> Result<Setup> {
    let plan = Plan::new(Geometry::owner_default(h, w)?, &traj.kx, &traj.ky, threads)?;
    let dcf = ramp_dcf(traj, spokes);
    let zero = C32::new(0.0, 0.0);
    let mut delta = vec![zero; h * w];
    delta[(h / 2) * w + w / 2] = C32::new(1.0, 0.0);
    let mut y = vec![zero; plan.samples()];
    forward_into(&plan, &delta, &mut y, threads)?;
    adjoint_into(&plan, &y, Some(&dcf), &mut delta, threads)?;
    let gain = delta[(h / 2) * w + w / 2].re;
    Ok(Setup { plan, dcf, gain })
}

/// The setup of `(h, w, sps, spokes)`, built on `threads` the first time it is asked for.
pub(crate) fn setup(
    h: usize,
    w: usize,
    sps: usize,
    spokes: usize,
    threads: usize,
) -> Result<Arc<Setup>> {
    let key = (h, w, sps, spokes);
    let held = |c: &[(Key, Arc<Setup>)]| c.iter().find(|(k, _)| *k == key).map(|(_, s)| s.clone());
    if let Some(s) = held(&cache().lock().unwrap_or_else(|e| e.into_inner())) {
        return Ok(s);
    }
    let s = Arc::new(build(key, threads)?);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(won) = held(&c) {
        return Ok(won);
    }
    if c.len() == KEEP {
        c.remove(0);
    }
    c.push((key, s.clone()));
    Ok(s)
}
