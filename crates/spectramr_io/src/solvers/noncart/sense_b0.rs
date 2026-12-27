//! SENSE over the NUFFT with off-resonance, time-segmented:
//! `A x = W^(1/2) sum_l b_l(t) N (p_l S x)`, `p_l(r) = exp(+i 2 pi f(r) tau_l)` (the sign of
//! `y(t) = sum_r S x exp(+i 2 pi f t) exp(-i k(t) r)`). The normal operator has a Toeplitz
//! kernel for each pair of segments, `N^H (W conj(b_l) b_m) N`, while [`Keys::fit`].

use super::super::ops::Operator;
use super::super::space::{C32, Coils, Lead, Space, num};
use super::pairs::{Keys, Segmented};
use super::segments::{interpolators, times};
use super::sense_nufft::{Off, sample_coils};
use super::transform::Ops;
use crate::core::error::{Error, Result};

pub struct SenseB0<S: Ops> {
    c: Coils,
    samples: Coils,
    /// The planes of the images and of the samples for the diagonal products, as coil expansions.
    image_diag: Coils,
    sample_diag: Coils,
    maps: Option<S::Vector>,
    root: S::Weights,
    lead: Lead,
    t: S::Transform,
    /// The normal operator's kernels; it is forward then adjoint without.
    pairs: Option<S::Segments>,
    /// `(p_l, b_l)` of each item and frame for the forward; none when only the adjoint is built.
    ahead: Vec<(S::Vector, S::Vector)>,
    /// `(conj(p_l), conj(b_l))`.
    back: Vec<(S::Vector, S::Vector)>,
    coil: S::Vector,
    part: S::Vector,
    data: S::Vector,
    term: S::Vector,
    weighted: S::Vector,
    normal_data: Option<S::Vector>,
    phased: S::Vector,
}

fn taken() -> Error {
    Error::Runtime("an off-resonance solve failed inside its operator".into())
}

/// What the off-resonance operator reads besides the trajectory.
pub struct Field<'a, S: Space> {
    /// `(items, frames, h, w)` in Hz, each leading dim 1 or the data's.
    pub map: &'a S::Weights,
    pub map_lead: Lead,
    /// `(M,)` seconds after excitation.
    pub times: &'a S::Weights,
    pub segments: usize,
}

impl<S: Ops> SenseB0<S> {
    pub fn new(
        s: &S,
        c: Coils,
        maps: Option<S::Vector>,
        off: &Off<S>,
        field: &Field<S>,
        (root, lead): (S::Weights, Lead),
        forward: bool,
    ) -> Result<Self> {
        let m = off.m();
        let samples = sample_coils(&c, m);
        let (hw, planes) = (c.grid.plane(), c.grid.items * c.grid.frames);
        let one = Lead {
            items: c.grid.items,
            frames: c.grid.frames,
        };
        // maps (items, frames, 1, coils, plane) times one plane per item and frame.
        let image_diag = Coils {
            sets: 1,
            maps: one,
            ..c
        };
        let sample_diag = Coils {
            maps: one,
            ..samples
        };
        let image = Coils {
            sets: 1,
            coils: 1,
            ..image_diag
        };
        let single = |v: Vec<f64>| v.into_iter().map(|v| v as f32).collect::<Vec<f32>>();
        let (f, ts) = match (s.host(field.map)?, s.host(field.times)?) {
            (Some(f), Some(ts)) => (single(f), single(ts)),
            // Measuring: the sizes do not depend on the values.
            _ => (
                vec![0.0; field.map_lead.items * field.map_lead.frames * hw],
                vec![0.0; m],
            ),
        };
        let tau = times(&ts, field.segments);
        // Interpolators of each field map given, from its own values: planes that share a map share
        // them, and an item does not read another's.
        let map_of = |q: usize| field.map_lead.at(q / c.grid.frames, q % c.grid.frames);
        let plane_of = |q: usize| &f[map_of(q) * hw..][..hw];
        let b = (f.chunks_exact(hw))
            .map(|map| interpolators(map, &ts, &tau))
            .collect::<Result<Vec<_>>>()?;
        let spec = off.spec(&c, (&root, lead), false)?;
        let t = s.transform(&spec)?;
        let (mut ahead, mut back) = (Vec::new(), Vec::new());
        // `(planes, l, h, w)`.
        let mut turns = vec![C32::default(); planes * tau.len() * hw];
        for (l, &at) in tau.iter().enumerate() {
            let p: Vec<C32> = (0..planes)
                .flat_map(|q| {
                    plane_of(q).iter().map(move |&v| {
                        let turn = std::f64::consts::TAU * f64::from(v) * at;
                        C32::new(turn.cos() as f32, turn.sin() as f32)
                    })
                })
                .collect();
            for (q, p) in p.chunks(hw).enumerate() {
                turns[(q * tau.len() + l) * hw..][..hw].copy_from_slice(p);
            }
            let bl: Vec<C32> = (0..planes)
                .flat_map(|q| b[map_of(q)][l * m..(l + 1) * m].iter())
                .map(|z| C32::new(z.re as f32, z.im as f32))
                .collect();
            let load = |v: &[C32], len: usize| -> Result<S::Vector> {
                let mut a = s.vector(len)?;
                s.load(v, &mut a)?;
                Ok(a)
            };
            let conj = |v: &[C32]| v.iter().map(C32::conj).collect::<Vec<_>>();
            // One vector holds all items: a length per item of `frames` planes.
            let (per_image, per_samples) = (image.image(), c.grid.frames * m);
            if forward {
                ahead.push((load(&p, per_image)?, load(&bl, per_samples)?));
            }
            back.push((load(&conj(&p), per_image)?, load(&conj(&bl), per_samples)?));
        }
        let pairs = match forward {
            false => None,
            true => {
                let b: Vec<C32> = (b.iter().flatten())
                    .map(|z| C32::new(z.re as f32, z.im as f32))
                    .collect();
                let by = Segmented {
                    l: tau.len(),
                    b: &b,
                    map: field.map_lead,
                    phase: &turns,
                };
                let keys = Keys::new(&spec, by.map);
                match keys.fit(by.l, spec.geo.image) {
                    true => Some(s.segments(&spec, &by, keys)?),
                    false => None,
                }
            }
        };
        Ok(SenseB0 {
            pairs,
            coil: s.vector(c.data())?,
            part: s.vector(c.data())?,
            data: s.vector(samples.data())?,
            term: s.vector(samples.data())?,
            weighted: s.vector(samples.data())?,
            phased: s.vector(c.data())?,
            normal_data: Some(s.vector(samples.data())?),
            c,
            samples,
            image_diag,
            sample_diag,
            maps,
            root,
            lead,
            t,
            ahead,
            back,
        })
    }

    /// `y = sum_l b_l N (p_l S x)`, without the weights.
    fn samples_of(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        if self.ahead.is_empty() {
            return Err(Error::Runtime("only the adjoint was built".into()));
        }
        match &self.maps {
            Some(m) => s.expand(&self.c, m, x, &mut self.coil)?,
            None => s.copy(x, &mut self.coil)?,
        }
        s.zero(y)?;
        for (p, b) in &self.ahead {
            s.expand(&self.image_diag, &self.coil, p, &mut self.part)?;
            s.nufft(&mut self.t, false, &self.part, &mut self.data)?;
            s.expand(&self.sample_diag, &self.data, b, &mut self.term)?;
            s.axpby(num(1.0), &self.term, num(1.0), y)?;
        }
        Ok(())
    }

    /// `x = S^H N^H W y`: the adjoint as if there were no field.
    pub(in crate::solvers) fn fieldless(
        &mut self,
        s: &S,
        y: &S::Vector,
        x: &mut S::Vector,
    ) -> Result<()> {
        s.copy(y, &mut self.weighted)?;
        for _ in 0..2 {
            s.weigh(&self.samples, (&self.root, self.lead), &mut self.weighted)?;
        }
        s.nufft(&mut self.t, true, &self.weighted, &mut self.coil)?;
        match &self.maps {
            Some(m) => s.combine(&self.c, m, &self.coil, x),
            None => s.copy(&self.coil, x),
        }
    }

    /// `out = S^H N^H W A x`, not Hermitian unless the field is 0.
    pub(in crate::solvers) fn fieldless_normal(
        &mut self,
        s: &S,
        x: &S::Vector,
        out: &mut S::Vector,
    ) -> Result<()> {
        let mut y = self.normal_data.take().ok_or_else(taken)?;
        self.samples_of(s, x, &mut y)?;
        let r = self.fieldless(s, &y, out);
        self.normal_data = Some(y);
        r
    }

    /// `x = S^H sum_l conj(p_l) N^H (conj(b_l) W^(power / 2) y)`.
    fn back(&mut self, s: &S, y: &S::Vector, power: usize, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.weighted)?;
        for _ in 0..power {
            s.weigh(&self.samples, (&self.root, self.lead), &mut self.weighted)?;
        }
        s.zero(&mut self.coil)?;
        for (p, b) in &self.back {
            s.expand(&self.sample_diag, &self.weighted, b, &mut self.data)?;
            s.nufft(&mut self.t, true, &self.data, &mut self.part)?;
            s.expand(&self.image_diag, &self.part, p, &mut self.phased)?;
            s.axpby(num(1.0), &self.phased, num(1.0), &mut self.coil)?;
        }
        match &self.maps {
            Some(m) => s.combine(&self.c, m, &self.coil, x),
            None => s.copy(&self.coil, x),
        }
    }
}

impl<S: Ops> Operator<S> for SenseB0<S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.samples.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.samples_of(s, x, y)?;
        s.weigh(&self.samples, (&self.root, self.lead), y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 1, x)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 2, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        if let Some(pairs) = &mut self.pairs {
            return match &self.maps {
                Some(m) => {
                    s.expand(&self.c, m, x, &mut self.coil)?;
                    s.segmented(pairs, &self.coil, &mut self.part)?;
                    s.combine(&self.c, m, &self.part, out)
                }
                None => s.segmented(pairs, x, out),
            };
        }
        let mut y = self.normal_data.take().ok_or_else(taken)?;
        self.samples_of(s, x, &mut y)?;
        let r = self.back(s, &y, 2, out);
        self.normal_data = Some(y);
        r
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        let mut r = self.normal_data.take().ok_or_else(taken)?;
        match x {
            Some(x) => {
                self.samples_of(s, x, &mut r)?;
                s.axpby(num(-1.0), y, num(1.0), &mut r)?;
            }
            None => s.copy(y, &mut r)?,
        }
        s.weigh(&self.samples, (&self.root, self.lead), &mut r)?;
        let done = s.dot(&r, &r, out);
        self.normal_data = Some(r);
        done
    }

    fn bound(&mut self, _: &S, _: &S::Scalars) -> Result<bool> {
        Ok(false)
    }
}
