//! SENSE on the aliased sets of [`AliasPlan`] (`degradations/catalogue/sense_core.py`). A plane is
//! the plan's rows by `w` columns: `(H, W)` of a slice, `(D H, W)` of a volume.
//! With `E` the `C x R` maps at a set's members, `A = E^H Psi^-1 E` and `A_l = A + 1e-6 mean(Re
//! diag A) I`: the g-factor is `g_j = sqrt(Re [A_l^-1]_jj Re A_jj)` (Pruessmann 1999, Eq. 13) and
//! the unfolding of the aliased coil values `y` is `A_l^-1 E^H Psi^-1 y` (Eq. 6).
//! [`Sense::unfold_difference`] unfolds with maps `S (1 + eps)` and with `S` and returns the
//! difference.
//!
//! Every point is solved in float64 through `linalg::inv` (the owner runs complex64 and LAPACK),
//! so a result differs from the owner's by its float32 rounding times the condition of `A_l`.
//! The sets of a row are independent; rows run on the pool. Peak memory: one `(H/R) W R` buffer
//! per call plus one scratch per thread.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::linalg::C64;
use super::super::kernels::linalg::inv::invert;
use super::alias::{AliasPlan, Pad, Row, gather, scatter};
use num_complex::Complex;

type C32 = Complex<f32>;

const LOAD: f64 = 1e-6;

pub struct Sense<'a> {
    pub plan: AliasPlan,
    pub coils: usize,
    pub w: usize,
    /// `Psi^-1`, `C x C` row-major; `None` is the identity.
    pub psi_inv: Option<&'a [f64]>,
}

#[derive(Default)]
struct Scratch {
    e: Vec<C64>,
    ep: Vec<C64>,
    t: Vec<C64>,
    a: Vec<C64>,
    loaded: Vec<C64>,
    ai: Vec<C64>,
    col: Vec<C64>,
    wcol: Vec<C64>,
    y: Vec<C64>,
    u: Vec<C64>,
    rhs: Vec<C64>,
    m: Vec<C64>,
    mp: Vec<C64>,
    gain: Vec<f32>,
    set: Vec<C32>,
    /// The rows of the set being solved.
    rows: Vec<Row>,
}

impl Sense<'_> {
    fn scratch(&self) -> Scratch {
        let (c, n) = (self.coils, self.plan.size());
        let z = |len| vec![C64::new(0.0, 0.0); len];
        Scratch {
            e: z(c * n),
            ep: z(c * n),
            t: z(c * n),
            a: z(n * n),
            loaded: z(n * n),
            ai: z(n * n),
            col: z(c),
            wcol: z(c),
            y: z(c),
            u: z(c),
            rhs: z(n),
            m: z(n),
            mp: z(n),
            gain: vec![0.0; n],
            set: vec![C32::default(); n],
            rows: Vec::with_capacity(n),
        }
    }

    /// `Psi^-1 v` for a `C`-vector.
    fn weigh(&self, v: &[C64], out: &mut [C64]) {
        let c = self.coils;
        match self.psi_inv {
            None => out.copy_from_slice(v),
            Some(p) => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = (0..c).map(|k| v[k] * p[i * c + k]).sum();
                }
            }
        }
    }

    /// `T = Psi^-1 E`, `A = E^H T` and `A_l^-1` into the scratch; `e` is `C x R`.
    fn normal(&self, e: &[C64], sc: &mut Scratch) -> Result<()> {
        let (c, n) = (self.coils, self.plan.size());
        for j in 0..n {
            (0..c).for_each(|k| sc.col[k] = e[k * n + j]);
            self.weigh(&sc.col, &mut sc.wcol);
            (0..c).for_each(|k| sc.t[k * n + j] = sc.wcol[k]);
        }
        for i in 0..n {
            for j in 0..n {
                sc.a[i * n + j] = (0..c).map(|k| e[k * n + i].conj() * sc.t[k * n + j]).sum();
            }
        }
        let load = LOAD * (0..n).map(|i| sc.a[i * n + i].re).sum::<f64>() / n as f64;
        sc.loaded.copy_from_slice(&sc.a);
        (0..n).for_each(|i| sc.loaded[i * n + i] += load);
        invert(&sc.loaded, n, &mut sc.ai)
    }

    /// `A_l^-1 E^H Psi^-1 y` with `Psi^-1 y` in `sc.u`, into `sc.m` (`sc.mp` when `prime`).
    fn unfold(&self, e: &[C64], sc: &mut Scratch, prime: bool) -> Result<()> {
        let n = self.plan.size();
        self.normal(e, sc)?;
        for j in 0..n {
            sc.rhs[j] = (0..self.coils).map(|k| e[k * n + j].conj() * sc.u[k]).sum();
        }
        let out = if prime { &mut sc.mp } else { &mut sc.m };
        for (j, o) in out.iter_mut().enumerate() {
            *o = (0..n).map(|k| sc.ai[j * n + k] * sc.rhs[k]).sum();
        }
        Ok(())
    }

    /// One buffer of `R` values per set point, then scattered to an `(H, W)` plane.
    fn sweep<R: Copy + Default + Send>(
        &self,
        threads: usize,
        point: impl Fn(usize, usize, &mut Scratch, &mut [R]) -> Result<()> + Sync,
    ) -> Result<Vec<R>> {
        let (n, w, sets) = (self.plan.size(), self.w, self.plan.sets());
        let mut buf = vec![R::default(); sets * w * n];
        let threads = scoped_par::threads_for(buf.len() * self.coils * 16, threads);
        scoped_par::try_for_each_run(&mut buf, w * n, threads, |first, run| -> Result<()> {
            let mut sc = self.scratch();
            for (k, row) in run.chunks_mut(w * n).enumerate() {
                sc.rows.clear();
                sc.rows.extend(self.plan.members(first + k));
                for (x, out) in row.chunks_mut(n).enumerate() {
                    point(first + k, x, &mut sc, out)?;
                }
            }
            Ok(())
        })?;
        let mut plane = vec![R::default(); self.plan.rows() * w];
        let mut rows = Vec::with_capacity(n);
        for (set, vals) in buf.chunks(w * n).enumerate() {
            rows.clear();
            rows.extend(self.plan.members(set));
            for (x, v) in vals.chunks(n).enumerate() {
                scatter(&mut plane, w, &rows, x, v);
            }
        }
        Ok(plane)
    }

    fn check(&self, len: usize) -> Result<()> {
        if len != self.coils * self.plan.rows() * self.w {
            return Err(Error::Value(format!(
                "{len} values are not ({}, {}, {}) coil planes",
                self.coils,
                self.plan.rows(),
                self.w
            )));
        }
        Ok(())
    }

    /// `g` on the `(H, W)` plane for maps `csm` of shape `(C, H, W)`.
    pub fn gfactor(&self, csm: &[C64], threads: usize) -> Result<Vec<f32>> {
        self.check(csm.len())?;
        let (n, hw) = (self.plan.size(), self.plan.rows() * self.w);
        self.sweep(threads, |_, x, sc, out: &mut [f32]| {
            let mut e = std::mem::take(&mut sc.e);
            for (k, o) in e.chunks_mut(n).enumerate() {
                gather(
                    &csm[k * hw..(k + 1) * hw],
                    self.w,
                    &sc.rows,
                    x,
                    Pad::Replicate,
                    o,
                );
            }
            let r = self.normal(&e, sc);
            for (j, o) in out.iter_mut().enumerate() {
                let g2 = sc.ai[j * n + j].re * sc.a[j * n + j].re;
                *o = (if g2 < 0.0 { 0.0 } else { g2 }).sqrt() as f32;
            }
            sc.e = e;
            r
        })
    }

    /// `A_l^-1 E^H Psi^-1 y` and the g-factor of every member of every set, on `(H, W)`: `y` is the
    /// `(C, H, W)` aliased coil images, read on the first `H / R` rows. 0 where a set has no map.
    pub fn unfold_sets(&self, csm: &[C64], y: &[C32], threads: usize) -> Result<Vec<(C32, f32)>> {
        self.check(csm.len())?;
        self.check(y.len())?;
        let (n, hw) = (self.plan.size(), self.plan.rows() * self.w);
        self.sweep(threads, |y0, x, sc, out: &mut [(C32, f32)]| {
            let mut e = std::mem::take(&mut sc.e);
            for (k, o) in e.chunks_mut(n).enumerate() {
                gather(
                    &csm[k * hw..(k + 1) * hw],
                    self.w,
                    &sc.rows,
                    x,
                    Pad::Replicate,
                    o,
                );
                let v = y[k * hw + y0 * self.w + x];
                sc.y[k] = C64::new(f64::from(v.re), f64::from(v.im));
            }
            let r = if e.iter().all(|v| v.norm_sqr() == 0.0) {
                out.fill(Default::default());
                Ok(())
            } else {
                self.weigh(&sc.y, &mut sc.u);
                self.unfold(&e, sc, false).map(|()| {
                    for (j, o) in out.iter_mut().enumerate() {
                        let g2 = sc.ai[j * n + j].re * sc.a[j * n + j].re;
                        let v = C32::new(sc.m[j].re as f32, sc.m[j].im as f32);
                        *o = (v, g2.max(0.0).sqrt() as f32);
                    }
                })
            };
            sc.e = e;
            r
        })
    }

    /// The `(H, W)` plane of `m' - m`, the unfoldings of the aliased `x` (`(C, H, W)`, zero past
    /// `H`) with the maps `csm` and with `csm (1 + eps)`; the caller multiplies it by each `S_c`.
    pub fn unfold_difference(
        &self,
        csm: &[C64],
        eps: &[f32],
        x: &[C32],
        threads: usize,
    ) -> Result<Vec<C32>> {
        self.check(csm.len())?;
        if eps.len() != csm.len() || x.len() != csm.len() {
            return Err(Error::Value(
                "eps, x and the maps must have one shape".into(),
            ));
        }
        let (n, hw) = (self.plan.size(), self.plan.rows() * self.w);
        self.sweep(threads, |_, xi, sc, out: &mut [C32]| {
            let (mut e, mut ep) = (std::mem::take(&mut sc.e), std::mem::take(&mut sc.ep));
            for k in 0..self.coils {
                let plane = k * hw..(k + 1) * hw;
                let row = k * n..(k + 1) * n;
                gather(
                    &csm[plane.clone()],
                    self.w,
                    &sc.rows,
                    xi,
                    Pad::Replicate,
                    &mut e[row.clone()],
                );
                gather(
                    &eps[plane.clone()],
                    self.w,
                    &sc.rows,
                    xi,
                    Pad::Replicate,
                    &mut sc.gain,
                );
                for (j, g) in sc.gain.iter().enumerate() {
                    ep[row.start + j] = e[row.start + j] * f64::from(1.0 + g);
                }
                gather(&x[plane], self.w, &sc.rows, xi, Pad::Zero, &mut sc.set);
                let sum = sc.set.iter().fold(C32::default(), |a, v| a + v);
                sc.y[k] = C64::new(f64::from(sum.re), f64::from(sum.im));
            }
            self.weigh(&sc.y, &mut sc.u);
            let r = self
                .unfold(&e, sc, false)
                .and_then(|()| self.unfold(&ep, sc, true));
            for (o, (a, b)) in out.iter_mut().zip(sc.mp.iter().zip(&sc.m)) {
                let d = a - b;
                *o = C32::new(d.re as f32, d.im as f32);
            }
            (sc.e, sc.ep) = (e, ep);
            r
        })
    }
}
