//! `t1_mp2rage`: T1 from the two MP2RAGE inversion times (Marques et al. 2010). The uniform image
//! `uni = Re(conj(s1) s2) / (|s1|^2 + |s2|^2)` cancels `M0`, receive field and `T2*`; T1 is looked
//! up in `uni(T1)` of the sequence's steady state, on its monotone branch.

use super::b1::{NOISE_SIGMA, SIGNIFICANCE, positive};
use super::{Lookup, Ops};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::fit::record_valid;
use crate::solvers::fit::{FIT, VALID, map};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::num;

/// Entries of the table, a power of two for the branch-free search of the kernels.
pub(super) const ENTRIES: usize = 4096;

const fn shots(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Int,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc,
    }
}

const fn number(name: &'static str, default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Number(default),
        must: Must::Above(0.0),
        doc,
    }
}

const PARAMS: &[ParamSpec] = &[
    positive(
        "ti1",
        "First inversion time, to the k-space centre of block 1, ms.",
    ),
    positive("ti2", "Second inversion time, ms."),
    positive("tr", "Time between inversions (MP2RAGE TR), ms."),
    positive(
        "tr_flash",
        "Repetition time of the gradient-echo shots, ms.",
    ),
    positive("flip1", "Flip angle of block 1, degrees."),
    positive("flip2", "Flip angle of block 2, degrees."),
    shots("shots_pre", "Shots of a block before its k-space centre."),
    shots("shots_post", "Shots of a block from its k-space centre on."),
    number("efficiency", 0.96, "Inversion efficiency, at most 1."),
    number("t1_min", 50.0, "Shortest T1 of the table, ms."),
    number("t1_max", 5000.0, "Longest T1 of the table, ms."),
    NOISE_SIGMA,
    SIGNIFICANCE,
];

pub static META: SolverMeta = SolverMeta {
    name: "t1_mp2rage",
    doc: "MP2RAGE T1: image 0 and 1 are the complex, coil-combined images of TI1 and TI2; uni = \
          Re(conj(s1) s2) / (|s1|^2 + |s2|^2), t1 by linear interpolation of the steady state's \
          monotone branch. No B1 correction. valid needs uni strictly inside the branch and \
          |s1|^2 + |s2|^2 above noise_sigma's noise.",
    citation: "Marques et al., NeuroImage 49:1271 (2010)",
    tier: 3,
    coupled: &["echo"],
    outputs: &[map("t1", "ms"), map("uni", "ratio"), VALID],
    params: &[PARAMS],
    refuse,
    ..FIT
};

/// The sequence the parameters describe.
struct Sequence {
    ti: [f64; 2],
    tr: f64,
    tr_flash: f64,
    flip: [f64; 2],
    shots: [usize; 2],
    efficiency: f64,
}

impl Sequence {
    fn new(p: &Params) -> Result<Self> {
        Ok(Sequence {
            ti: [p.number("ti1")?, p.number("ti2")?],
            tr: p.number("tr")?,
            tr_flash: p.number("tr_flash")?,
            flip: [p.number("flip1")?, p.number("flip2")?],
            shots: [p.count("shots_pre")?, p.count("shots_post")?],
            efficiency: p.number("efficiency")?,
        })
    }

    /// The three recovery delays: before block 1, between the blocks, after block 2.
    fn delays(&self) -> [f64; 3] {
        let [pre, post] = self.shots.map(|n| n as f64 * self.tr_flash);
        [
            self.ti[0] - pre,
            self.ti[1] - self.ti[0] - pre - post,
            self.tr - self.ti[1] - post,
        ]
    }

    /// `uni` at `t1`. Magnetisation is followed as `m * start + b` through one cycle from the
    /// inversion, whose steady state is `start = b / (1 - m)`.
    fn uni(&self, t1: f64) -> f64 {
        let [pre, post] = self.shots;
        let delay = self.delays();
        let (mut m, mut b) = (-self.efficiency, 0.0);
        let decay = |t: f64| (-t / t1).exp();
        let flash = decay(self.tr_flash);
        let relax = |m: &mut f64, b: &mut f64, e: f64| {
            *m *= e;
            *b = *b * e + 1.0 - e;
        };
        let mut signal = [(0.0, 0.0); 2];
        for k in 0..2 {
            let a = self.flip[k].to_radians();
            relax(&mut m, &mut b, decay(delay[k]));
            for n in 0..pre + post {
                if n == pre {
                    signal[k] = (a.sin() * m, a.sin() * b);
                }
                (m, b) = (m * a.cos(), b * a.cos());
                relax(&mut m, &mut b, flash);
            }
            if post == 0 {
                signal[k] = (a.sin() * m, a.sin() * b);
            }
        }
        relax(&mut m, &mut b, decay(delay[2]));
        let start = b / (1.0 - m);
        let [s1, s2] = signal.map(|(m, b)| m * start + b);
        s1 * s2 / (s1 * s1 + s2 * s2)
    }
}

/// `[uni descending; ENTRIES]` then `[t1; ENTRIES]` of the monotone branch, from the largest `uni`
/// to the smallest after it; its last pair repeats to the fixed length.
fn table(q: &Sequence, (t1_min, t1_max): (f64, f64)) -> Result<Vec<f64>> {
    let step = (t1_max / t1_min).ln() / (ENTRIES - 1) as f64;
    let t1: Vec<f64> = (0..ENTRIES)
        .map(|k| t1_min * (step * k as f64).exp())
        .collect();
    let each = |run: &[f64]| run.iter().map(|&t| q.uni(t)).collect::<Vec<f64>>();
    let uni = map_runs(&t1, threads()?, each).concat();
    let first = (0..ENTRIES).fold(0, |a, k| if uni[k] > uni[a] { k } else { a });
    let mut last = first;
    while last + 1 < ENTRIES && uni[last + 1] < uni[last] {
        last += 1;
    }
    if last == first {
        return Err(Error::Value(
            "t1_mp2rage: uni does not fall with T1 anywhere in [t1_min, t1_max]".into(),
        ));
    }
    let at = |k: usize| (first + k).min(last);
    let mut out: Vec<f64> = (0..ENTRIES).map(|k| uni[at(k)]).collect();
    out.extend((0..ENTRIES).map(|k| t1[at(k)]));
    Ok(out)
}

/// `k` with `exp(-k) (1 + k) = alpha`: `|s1|^2 + |s2|^2` of pure complex noise is above
/// `2 k sigma^2` with chance `alpha`.
fn noise_level(alpha: f64) -> f64 {
    let (mut low, mut high) = (0.0f64, 800.0f64);
    for _ in 0..100 {
        let k = 0.5 * (low + high);
        match (-k).exp() * (1.0 + k) > alpha {
            true => low = k,
            false => high = k,
        }
    }
    high
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let q = Sequence::new(p)?;
    let range = (p.number("t1_min")?, p.number("t1_max")?);
    let (frames, coils) = (s.coils.grid.frames, s.coils.coils);
    let alpha = p.number("significance")?;
    let fits = frames == 2
        && coils == 1
        && q.shots[0] + q.shots[1] > 0
        && q.shots[0] + q.shots[1] <= 100_000
        && q.delays().iter().all(|&d| d >= 0.0)
        && q.flip.iter().all(|&a| a <= 90.0)
        && q.efficiency <= 1.0
        && range.0 < range.1
        && alpha < 1.0;
    if !fits {
        return Err(Error::Value(format!(
            "t1_mp2rage: needs complex images (..., 2, H, W), at least one shot, delays >= 0 \
             (got {:?} ms), flip angles <= 90, efficiency <= 1, t1_min < t1_max and significance \
             < 1; got {frames} images, {coils} coil(s)",
            q.delays()
        )));
    }
    Ok(())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let hw = i.coils.grid.plane();
    let sigma = p.number("noise_sigma")?;
    let values = table(
        &Sequence::new(p)?,
        (p.number("t1_min")?, p.number("t1_max")?),
    )?;
    let table = s.table(2 * ENTRIES, Some(&values))?;
    let job = Lookup {
        h_w: hw,
        entries: ENTRIES,
        power_min: 2.0 * noise_level(p.number("significance")?) * sigma * sigma,
    };
    let mut planes = s.vector(3 * hw)?;
    s.lookup_uni(&job, &table, i.y.kspace()?, &mut planes)?;
    s.unstack(hw, &planes, out)?;
    record_valid(s, &out[2], hw, rec)?;
    // The branch's ends: the table's `t1` column.
    rec.put(s, Stat::T1BranchMin, num(values[ENTRIES]))?;
    rec.put(s, Stat::T1BranchMax, num(values[2 * ENTRIES - 1]))?;
    rec.done(s)
}
