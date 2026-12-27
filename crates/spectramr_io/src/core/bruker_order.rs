//! Which phase encoding, object and repetition each stored ParaVision scan belongs to.
//!
//! The acquisition loops nest, fastest first: `ACQ_phase_factor` (lines of one echo train), `NI`
//! (objects: slices, echoes, frames), the remaining phase encodings, `NR`. Scan
//! `e + pf (o + NI (g + G r))` therefore holds encoding `p = pf g + e` of object `o`. `PVM_EncSteps1` and `PVM_EncSteps2`
//! (or the paired lists `PVM_EncGenSteps1/2`) give the k-space step of `p`, relative to the centre
//! of k-space, and `ACQ_obj_order` the object `o`.
//!
//! The step lists are applied only where they describe the scans: not for EPI trains (one scan
//! holds many lines), radial or spiral readouts, or spectroscopic encoding. There the encoding
//! number is counted in acquisition order and `line_order` says so. When the scan count is no
//! product of these loops (raw jobs that store every average), no order is reported at all.

use super::bruker_layout::Experiment;
use super::error::{Error, Result};

pub struct Order {
    phase_factor: usize,
    objects: usize,
    /// Phase encodings per object and repetition.
    encodings: usize,
    /// Steps along the first phase direction when encodings are counted in acquisition order.
    first: usize,
    steps: Option<(Vec<i64>, Vec<i64>)>,
    /// `ACQ_obj_order` when it is a permutation of the objects.
    object_order: Option<Vec<usize>>,
    pub source: &'static str,
}

/// What one scan holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    /// Steps from the centre of k-space, `None` when only the acquisition order is known.
    pub ky: Option<i64>,
    pub kz: Option<i64>,
    /// The same steps counted from the smallest, or the acquisition order.
    pub step1: u32,
    pub step2: u32,
    pub object: u32,
    pub repetition: u32,
}

/// True when one stored scan is a whole echo train (EPI).
fn is_train(exp: &Experiment) -> Result<bool> {
    Ok(exp.word("ACQ_scan_size")?.as_deref() == Some("ACQ_phase_factor_scans"))
}

/// True when the scans are single Cartesian lines, so the step lists apply.
fn cartesian(exp: &Experiment) -> Result<bool> {
    let other = ["NPro", "PVM_SpiralNbOfInterleaves"]
        .iter()
        .any(|k| exp.method.has(k));
    let spatial = exp
        .acqp
        .values("ACQ_dim_desc")?
        .is_none_or(|d| d.iter().all(|w| w.eq_ignore_ascii_case("spatial")));
    Ok(!is_train(exp)? && !other && spatial)
}

type Steps = (Vec<i64>, Vec<i64>);

/// The `(ky, kz)` steps of `encodings` scans and the parameter they come from.
fn steps(exp: &Experiment, encodings: usize) -> Result<Option<(Steps, &'static str)>> {
    if !cartesian(exp)? {
        return Ok(None);
    }
    let three_d = exp.acqp.int("ACQ_dim")? == Some(3);
    let list = |k: &str| exp.method.ints(k).map(Option::unwrap_or_default);
    let (g1, g2) = (list("PVM_EncGenSteps1")?, list("PVM_EncGenSteps2")?);
    if g1.len() == encodings && (!three_d || g2.len() == encodings) {
        let kz = if three_d { g2 } else { vec![0; encodings] };
        return Ok(Some(((g1, kz), "PVM_EncGenSteps1")));
    }
    let s1 = list("PVM_EncSteps1")?;
    let s2 = if three_d {
        list("PVM_EncSteps2")?
    } else {
        vec![0]
    };
    if s1.is_empty() || s1.len().checked_mul(s2.len()) != Some(encodings) {
        return Ok(None);
    }
    let ky = s1.iter().copied().cycle().take(encodings).collect();
    let kz = s2
        .iter()
        .flat_map(|&z| std::iter::repeat_n(z, s1.len()))
        .collect();
    Ok(Some(((ky, kz), "PVM_EncSteps1")))
}

impl Order {
    /// The order of `scans` stored scans, `None` when their count does not fit the loops.
    pub fn new(exp: &Experiment, scans: usize) -> Result<Option<Self>> {
        let (objects, repetitions) = (exp.count("NI", 1)?, exp.count("NR", 1)?);
        let phase_factor = if is_train(exp)? {
            1
        } else {
            exp.count("ACQ_phase_factor", 1)?
        };
        let fits = objects
            .checked_mul(repetitions)
            .filter(|&n| scans.is_multiple_of(n))
            .map(|n| scans / n)
            .filter(|e| e.is_multiple_of(phase_factor));
        let Some(encodings) = fits else {
            return Ok(None);
        };
        let size = exp.acqp.ints("ACQ_size")?.unwrap_or_default();
        let first = match size.get(1) {
            Some(&n) => usize::try_from(n).unwrap_or(0),
            None => encodings,
        };
        let found = steps(exp, encodings)?;
        let declared = size[1.min(size.len())..]
            .iter()
            .try_fold(1usize, |p, &n| p.checked_mul(usize::try_from(n).ok()?));
        // Without a step list only the declared matrix proves that the scans are these loops.
        if found.is_none() && (size.is_empty() || declared != Some(encodings)) {
            return Ok(None);
        }
        let object_order = exp.acqp.ints("ACQ_obj_order")?.and_then(|v| {
            let v: Vec<usize> = v
                .iter()
                .map(|&o| usize::try_from(o).ok())
                .collect::<Option<_>>()?;
            let mut seen = vec![false; objects];
            v.iter().for_each(|&o| {
                if let Some(s) = seen.get_mut(o) {
                    *s = true;
                }
            });
            (v.len() == objects && seen.iter().all(|&s| s)).then_some(v)
        });
        let source = found.as_ref().map_or("acquisition", |f| f.1);
        Ok(Some(Order {
            phase_factor,
            objects,
            encodings,
            first: first.max(1),
            steps: found.map(|f| f.0),
            object_order,
            source,
        }))
    }

    /// The smallest (ky, kz) step, so `step = k - smallest`.
    pub fn smallest(&self) -> Option<(i64, i64)> {
        let (y, z) = self.steps.as_ref()?;
        Some((*y.iter().min()?, *z.iter().min()?))
    }

    pub fn has_object_order(&self) -> bool {
        self.object_order.is_some()
    }

    /// The counters of every scan of `picked`.
    pub fn counters(&self, picked: impl Iterator<Item = usize>) -> Result<Vec<Line>> {
        let smallest = self.smallest();
        picked.map(|l| self.line(l, smallest)).collect()
    }

    fn line(&self, scan: usize, smallest: Option<(i64, i64)>) -> Result<Line> {
        let small = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Value(format!("line counter {v} is too large")))
        };
        let train = self.phase_factor * self.objects;
        let (repetition, rest) = (
            scan / (self.encodings * self.objects),
            scan % (self.encodings * self.objects),
        );
        let (group, inner) = (rest / train, rest % train);
        let object = inner / self.phase_factor;
        let p = group * self.phase_factor + inner % self.phase_factor;
        let from = |k: i64, min: i64| {
            k.checked_sub(min)
                .and_then(|d| u32::try_from(d).ok())
                .ok_or_else(|| Error::Value(format!("phase encoding step {k} is out of range")))
        };
        let (ky, kz, step1, step2) = match (&self.steps, smallest) {
            (Some((y, z)), Some((y0, z0))) => {
                (Some(y[p]), Some(z[p]), from(y[p], y0)?, from(z[p], z0)?)
            }
            _ => (None, None, small(p % self.first)?, small(p / self.first)?),
        };
        Ok(Line {
            ky,
            kz,
            step1,
            step2,
            object: small(self.object_order.as_ref().map_or(object, |o| o[object]))?,
            repetition: small(repetition)?,
        })
    }
}
