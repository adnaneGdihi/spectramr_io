//! Extended phase graph of a fast-spin-echo train (`physics/epg.py::simulate_full_epg_fse`, the
//! one EPG owner): per voxel, `num_states` configuration states `F+`, `F-`, `Z` after a
//! `b1 excitation_deg` pulse, then per echo a half-spacing relaxation, a dephasing shift, the
//! `b1 refocusing_deg` refocusing mixing, a second relaxation and shift; echo `n` is `F+(0)`.
//!
//! The owner's states are complex64, but with real inputs every operand is real and the shift's
//! `conj` of a real state is itself, so the imaginary parts stay exactly zero: the states here are
//! float32 and the echo is the owner's real part (its imaginary part is a signed zero).
//!
//! Equivalence: the owner's float32 order, operation by operation (`b1 f32(fa π / 180)`,
//! `exp(reciprocal(t) f32(-esp / 2))` as torch's scalar division, `sin(α / 2)^2` as `s s`, sums
//! left to right, no fused multiply-add). The eight transcendental values (`sin`/`cos` of the two
//! angles and the half angle, two `exp`) are libm here and SLEEF in torch, so each may differ by an
//! ulp or two; the echoes then differ by the train's sensitivity to them (`tests_epg.rs` derives
//! the bound). Peak memory: `3 num_states` float32 per call, reused across voxels.

use super::super::core::error::{Error, Result};

/// The train: flip angles in degrees, echo spacing in ms, `num_states` dephasing states
/// (the owner's default is `etl + 1`).
#[derive(Clone, Copy, Debug)]
pub struct FseTrain {
    pub excitation_deg: f64,
    pub refocusing_deg: f64,
    pub etl: usize,
    pub esp_ms: f64,
    pub num_states: usize,
}

impl FseTrain {
    /// The owner's defaults for the states: `etl + 1`.
    pub fn new(excitation_deg: f64, refocusing_deg: f64, etl: usize, esp_ms: f64) -> Self {
        Self {
            excitation_deg,
            refocusing_deg,
            etl,
            esp_ms,
            num_states: etl + 1,
        }
    }
}

/// Reusable state of one voxel's simulation.
pub struct Epg {
    train: FseTrain,
    fp: Vec<f32>,
    fm: Vec<f32>,
    z: Vec<f32>,
}

/// One dephasing shift: `F+(k) = F+(k - 1)`, `F-(k) = F-(k + 1)` with `F-(S - 1) = 0`, and
/// `F+(0) = conj(F-(0))` after the `F-` roll.
fn shift(fp: &mut [f32], fm: &mut [f32]) {
    fp.rotate_right(1);
    fm.rotate_left(1);
    let last = fm.len() - 1;
    fm[last] = 0.0;
    fp[0] = fm[0];
}

/// `F *= E2`, `Z *= E1`, then `Z(0) += rec`.
fn relax(fp: &mut [f32], fm: &mut [f32], z: &mut [f32], e1: f32, e2: f32, rec: f32) {
    fp.iter_mut().chain(fm.iter_mut()).for_each(|v| *v *= e2);
    z.iter_mut().for_each(|v| *v *= e1);
    z[0] += rec;
}

impl Epg {
    pub fn new(train: FseTrain) -> Result<Self> {
        if train.num_states == 0 {
            return Err(Error::Value("an EPG needs at least one state".into()));
        }
        let s = train.num_states;
        Ok(Self {
            train,
            fp: vec![0.0; s],
            fm: vec![0.0; s],
            z: vec![0.0; s],
        })
    }

    /// The `etl` echoes `F+(0)` (real) of one voxel into `echoes`.
    pub fn echoes(&mut self, rho: f32, t1: f32, t2: f32, b1: f32, echoes: &mut [f32]) {
        let c = Coefs::new(&self.train, rho, t1, t2, b1);
        self.run(&c, echoes);
    }

    /// The recursion on given coefficients (the bound in `tests_epg.rs` runs it on `|c|`).
    pub(super) fn run(&mut self, c: &Coefs, echoes: &mut [f32]) {
        debug_assert_eq!(echoes.len(), self.train.etl);
        let (fp, fm, z) = (&mut self.fp, &mut self.fm, &mut self.z);
        fp.fill(0.0);
        fm.fill(0.0);
        z.fill(0.0);
        fp[0] = c.ex_sin * c.rho;
        z[0] = c.ex_cos * c.rho;
        for echo in echoes.iter_mut() {
            relax(fp, fm, z, c.e1, c.e2, c.rec);
            shift(fp, fm);
            for ((p, m), q) in fp.iter_mut().zip(fm.iter_mut()).zip(z.iter_mut()) {
                let (a, b, s) = (*p, *m, *q);
                *p = c.cos_sq * a + c.sin_sq * b + c.sin_a * s;
                // `x - y` is `x + (-y)` bit for bit, so the owner's subtraction is this sum.
                *m = c.sin_sq * a + c.cos_sq * b + c.neg_sin_a * s;
                *q = c.zm * a + c.zp * b + c.cos_a * s;
            }
            relax(fp, fm, z, c.e1, c.e2, c.rec);
            shift(fp, fm);
            *echo = fp[0];
        }
    }
}

/// The values the recursion reads, each rounded as the owner rounds it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Coefs {
    pub rho: f32,
    pub ex_sin: f32,
    pub ex_cos: f32,
    pub sin_a: f32,
    pub neg_sin_a: f32,
    pub cos_a: f32,
    pub sin_sq: f32,
    pub cos_sq: f32,
    pub zm: f32,
    pub zp: f32,
    pub e1: f32,
    pub e2: f32,
    pub rec: f32,
}

impl Coefs {
    pub(super) fn new(tr: &FseTrain, rho: f32, t1: f32, t2: f32, b1: f32) -> Self {
        let rad = |deg: f64| (deg * std::f64::consts::PI / 180.0) as f32;
        let (ex, rf) = (b1 * rad(tr.excitation_deg), b1 * rad(tr.refocusing_deg));
        let (sh, ch) = ((rf / 2.0).sin(), (rf / 2.0).cos());
        let half = (-(tr.esp_ms / 2.0)) as f32;
        let (e1, e2) = (((1.0 / t1) * half).exp(), ((1.0 / t2) * half).exp());
        let sin_a = rf.sin();
        Self {
            rho,
            ex_sin: ex.sin(),
            ex_cos: ex.cos(),
            sin_a,
            neg_sin_a: -sin_a,
            cos_a: rf.cos(),
            sin_sq: sh * sh,
            cos_sq: ch * ch,
            zm: -0.5 * sin_a,
            zp: 0.5 * sin_a,
            e1,
            e2,
            rec: rho * (1.0 - e1),
        }
    }

    #[cfg(test)]
    /// Every value's magnitude: the recursion then sums `|path|` over the coherence pathways.
    pub(super) fn abs(&self) -> Self {
        let a = |v: f32| v.abs();
        Self {
            rho: a(self.rho),
            ex_sin: a(self.ex_sin),
            ex_cos: a(self.ex_cos),
            sin_a: a(self.sin_a),
            neg_sin_a: a(self.neg_sin_a),
            cos_a: a(self.cos_a),
            sin_sq: self.sin_sq,
            cos_sq: self.cos_sq,
            zm: a(self.zm),
            zp: a(self.zp),
            e1: self.e1,
            e2: self.e2,
            rec: a(self.rec),
        }
    }
}
