//! The lane's operations on host slices.

use super::super::space::{C32, Coef, Corner, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{Along, Group, Lines, Ops, Set, Stencil};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};

/// The indices of the added and of the subtracted term of `S x` at index `i` of an axis of `n`.
fn taps(i: usize, n: usize, op: Stencil) -> (Option<usize>, Option<usize>) {
    let next = |i| if i + 1 == n { 0 } else { i + 1 };
    let prev = |i| if i == 0 { n - 1 } else { i - 1 };
    match (op.adjoint, op.neumann) {
        (false, false) => (Some(next(i)), Some(i)),
        (false, true) if i + 1 == n => (None, None),
        (false, true) => (Some(i + 1), Some(i)),
        (true, false) => (Some(prev(i)), Some(i)),
        (true, true) => ((i > 0).then(|| i - 1), (i + 1 < n).then_some(i)),
    }
}

/// `out = (add ? out : 0) + k (plus - minus)`, each term absent as 0.
fn combine(out: &mut C32, k: f32, add: bool, plus: Option<C32>, minus: Option<C32>) {
    let v = (plus.unwrap_or_default() - minus.unwrap_or_default()) * k;
    *out = if add { *out + v } else { v };
}

/// The elements `from..` of a block, written into `out`; `x` is the source block.
fn apply(
    (h, w): (usize, usize),
    op: Stencil,
    (k, add): (f32, bool),
    x: &[C32],
    from: usize,
    out: &mut [C32],
) {
    if op.along == Along::Block {
        let src = &x[from..from + out.len()];
        (out.iter_mut().zip(src)).for_each(|(o, &v)| combine(o, k, add, Some(v), None));
        return;
    }
    let mut done = 0;
    while done < out.len() {
        let e = from + done;
        let (plane, row, col) = (e / (h * w) * h * w, e / w % h, e % w);
        let len = (w - col).min(out.len() - done);
        let seg = &mut out[done..done + len];
        if op.along == Along::H {
            let (p, m) = taps(row, h, op);
            let at = |r: usize| &x[plane + r * w + col..plane + r * w + col + len];
            let (p, m) = (p.map(at), m.map(at));
            for (j, o) in seg.iter_mut().enumerate() {
                combine(o, k, add, p.map(|s| s[j]), m.map(|s| s[j]));
            }
        } else {
            let line = &x[plane + row * w..plane + (row + 1) * w];
            for (j, o) in seg.iter_mut().enumerate() {
                let (p, m) = taps(col + j, w, op);
                combine(o, k, add, p.map(|c| line[c]), m.map(|c| line[c]));
            }
        }
        done += len;
    }
}

/// The components of the elements `at..` of one item, in `corner` or not.
fn shrink(
    parts: &mut [&mut [C32]],
    at: usize,
    r: f64,
    op: Group,
    (h, w): (usize, usize),
    c: Corner,
) {
    for j in 0..parts[0].len() {
        let p = (at + j) % (h * w);
        if p / w < c.0 && p % w < c.1 {
            continue;
        }
        let mut sum = 0.0;
        for part in parts.iter() {
            let (re, im) = (f64::from(part[j].re), f64::from(part[j].im));
            sum += re * re + im * im;
        }
        let g = sum.sqrt();
        let factor = match op {
            Group::Soft => (if g > r { 1.0 - r / g } else { 0.0 }) as f32,
            Group::Clip => (if g > r { r / g } else { 1.0 }) as f32,
            Group::Norm => {
                parts[0][j] = C32::new(g as f32, 0.0);
                (parts.iter_mut().skip(1)).for_each(|p| p[j] = C32::default());
                continue;
            }
        };
        parts.iter_mut().for_each(|p| p[j] *= factor);
    }
}

fn project(set: Set, p: Option<C32>, x: C32) -> C32 {
    let p = p.unwrap_or_default();
    match set {
        Set::Real => C32::new(x.re, 0.0),
        Set::NonNeg => C32::new(if x.re < 0.0 { 0.0 } else { x.re }, 0.0),
        Set::Phase => p * (x.re * p.re + x.im * p.im),
        Set::Demodulated => C32::new(x.re * p.re + x.im * p.im, 0.0),
        Set::InverseRoot => C32::new(if x.re > 0.0 { (1.0 / x.re).sqrt() } else { 0.0 }, 0.0),
        Set::Modulus | Set::Phasor => {
            let (re, im) = (f64::from(x.re), f64::from(x.im));
            let m = (re * re + im * im).sqrt();
            if set == Set::Modulus {
                p * m as f32
            } else if m > 0.0 {
                C32::new((re / m) as f32, (im / m) as f32)
            } else {
                C32::new(1.0, 0.0)
            }
        }
    }
}

/// The weights of one plane: a value per line, from the sampled run through the centre line.
fn line_plane(mask: &[f32], (h, w): (usize, usize), along_h: bool, kind: Lines, out: &mut [f32]) {
    let n = if along_h { h } else { w };
    let at = |j: usize| if along_h { mask[j * w] } else { mask[j] };
    let c = n / 2;
    let lo = (0..c).rev().take_while(|&j| at(j) != 0.0).count();
    let hi = (c + 1..n).take_while(|&j| at(j) != 0.0).count();
    let half = lo.min(hi);
    let sign = if hi >= lo { 1.0 } else { -1.0 };
    let value: Vec<f32> = (0..n)
        .map(|j| {
            let k = j as f64 - c as f64;
            let edge = (half + 1) as f64;
            match kind {
                Lines::Hann if k.abs() <= half as f64 => {
                    (0.5 + 0.5 * (std::f64::consts::PI * k / edge).cos()) as f32
                }
                // k = -n / 2 of an even n is its own mirror: counted once.
                Lines::Ramp if at(j) != 0.0 && j == 0 && n % 2 == 0 => 1.0,
                Lines::Ramp if at(j) != 0.0 => (1.0 + sign * k / edge).clamp(0.0, 2.0) as f32,
                _ => 0.0,
            }
        })
        .collect();
    for (e, v) in out.iter_mut().enumerate() {
        *v = value[if along_h { e / w } else { e % w }];
    }
}

/// Elements of a task of [`CpuSpace::group`].
const CHUNK: usize = 4096;

impl Ops for CpuSpace<'_> {
    fn stencil(
        &self,
        plane: (usize, usize),
        m: usize,
        op: Stencil,
        (k, add): (f64, bool),
        (x, cx): (&Self::Vector, usize),
        (y, cy): (&mut Self::Vector, usize),
    ) -> Result<()> {
        let (x, y) = (x.get(), y.get_mut()?);
        let (nx, ny) = (self.per_item(x.len())?, self.per_item(y.len())?);
        fits(plane, m, (cx, nx), (cy, ny))?;
        let k = k as f32;
        self.each(y, |i, at, chunk| {
            let start = at - i * ny;
            let from = start.max(cy * m);
            let to = (start + chunk.len()).min((cy + 1) * m);
            if from < to {
                let src = &x[i * nx + cx * m..i * nx + (cx + 1) * m];
                let out = &mut chunk[from - start..to - start];
                apply(plane, op, (k, add), src, from - cy * m, out);
            }
        })
    }

    fn group(
        &self,
        r: Coef<Self::Scalars>,
        comps: usize,
        op: Group,
        plane: (usize, usize),
        corner: Corner,
        x: &mut Self::Vector,
    ) -> Result<()> {
        let x = x.get_mut()?;
        let n = self.per_item(x.len())?;
        if comps == 0 || n % comps != 0 || !(n / comps).is_multiple_of((plane.0 * plane.1).max(1)) {
            return Err(Error::Value(format!(
                "{n} elements are not {comps} blocks of planes {plane:?}"
            )));
        }
        let radius: Vec<f64> = match r.s {
            Some(s) => s.get().iter().map(|v| v * r.k).collect(),
            None => vec![r.k; self.items()],
        };
        let t = threads_for(4 * std::mem::size_of_val(x), self.threads());
        let mut tasks = Vec::new();
        for (i, item) in x.chunks_mut(n.max(1)).enumerate() {
            let m = n / comps;
            let mut split: Vec<_> = item.chunks_mut(m).map(|c| c.chunks_mut(CHUNK)).collect();
            for k in 0..m.div_ceil(CHUNK) {
                let parts: Vec<&mut [C32]> = split.iter_mut().filter_map(Iterator::next).collect();
                tasks.push((i, k * CHUNK, parts));
            }
        }
        try_for_each_owned(tasks, t, |(i, at, mut parts)| {
            shrink(&mut parts, at, radius[i], op, plane, corner);
            Ok(())
        })
    }

    fn line_weights(
        &self,
        (mask, lead): (&CpuWeights, Lead),
        (h, w): (usize, usize),
        along_h: bool,
        kind: Lines,
    ) -> Result<Self::Weights> {
        let mask = mask.get();
        if mask.len() != lead.items * lead.frames * h * w {
            return Err(Error::Value("line weights: not one plane per lead".into()));
        }
        let mut out = vec![0.0; mask.len()];
        for (plane, out) in mask
            .chunks((h * w).max(1))
            .zip(out.chunks_mut((h * w).max(1)))
        {
            line_plane(plane, (h, w), along_h, kind, out);
        }
        Ok(CpuWeights::Own(out))
    }

    fn project(&self, set: Set, p: Option<&CpuVector>, x: &mut Self::Vector) -> Result<()> {
        let p = p.map(CpuVector::get);
        let x = x.get_mut()?;
        if p.is_some_and(|p| p.len() != x.len()) {
            return Err(Error::Value("project: the phasors differ in length".into()));
        }
        if p.is_none() && matches!(set, Set::Phase | Set::Modulus | Set::Demodulated) {
            return Err(Error::Value(format!("project: {set:?} needs phasors")));
        }
        self.each(x, |_, at, chunk| {
            for (j, v) in chunk.iter_mut().enumerate() {
                *v = project(set, p.map(|p| p[at + j]), *v);
            }
        })
    }
}

/// Both blocks lie in their items, and a block is whole planes.
fn fits(
    (h, w): (usize, usize),
    m: usize,
    (cx, nx): (usize, usize),
    (cy, ny): (usize, usize),
) -> Result<()> {
    if !m.is_multiple_of((h * w).max(1)) || (cx + 1) * m > nx || (cy + 1) * m > ny {
        return Err(Error::Value(format!(
            "stencil: blocks {cx} and {cy} of {m} elements in items of {nx} and {ny}"
        )));
    }
    Ok(())
}
