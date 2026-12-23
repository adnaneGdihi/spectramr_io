//! The lane's operations on host slices.

use super::super::space::{C32, Coef, Corner, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{Along, Group, Lines, Ops, Set, Stencil};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use multiversion::multiversion;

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

/// `out = (add ? out : 0) + k (plus - minus)`, each term absent as 0: which of them there are is
/// decided once, so the loops have no branch.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn combine(out: &mut [C32], k: f32, add: bool, plus: Option<&[C32]>, minus: Option<&[C32]>) {
    fn each(out: &mut [C32], add: bool, a: &[C32], f: impl Fn(C32) -> C32) {
        match add {
            true => out.iter_mut().zip(a).for_each(|(o, &a)| *o += f(a)),
            false => out.iter_mut().zip(a).for_each(|(o, &a)| *o = f(a)),
        }
    }
    match (plus, minus) {
        (Some(p), Some(m)) => {
            let pairs = out.iter_mut().zip(p).zip(m);
            match add {
                true => pairs.for_each(|((o, &p), &m)| *o += (p - m) * k),
                false => pairs.for_each(|((o, &p), &m)| *o = (p - m) * k),
            }
        }
        (Some(p), None) => each(out, add, p, |a| a * k),
        (None, Some(m)) => each(out, add, m, |a| a * -k),
        (None, None) if !add => out.fill(C32::default()),
        (None, None) => {}
    }
}

/// The elements `col..col + out.len()` of the differences along a `line` of the width.
fn along_line(line: &[C32], col: usize, op: Stencil, (k, add): (f32, bool), out: &mut [C32]) {
    let w = line.len();
    // Where both neighbours are a fixed offset away.
    let first = usize::from(op.adjoint);
    let last = w - usize::from(!op.adjoint || op.neumann);
    let (lo, hi) = (col.max(first), (col + out.len()).min(last));
    if lo < hi {
        let next = lo + 1 - 2 * first;
        let (plus, minus) = (&line[next..next + (hi - lo)], &line[lo..hi]);
        combine(
            &mut out[lo - col..hi - col],
            k,
            add,
            Some(plus),
            Some(minus),
        );
    }
    let edges = (col..col + out.len()).filter(|&j| j < lo || j >= hi.max(lo));
    for j in edges {
        let (p, m) = taps(j, w, op);
        let at = |c: usize| std::slice::from_ref(&line[c]);
        combine(&mut out[j - col..=j - col], k, add, p.map(at), m.map(at));
    }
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
        return combine(out, k, add, Some(src), None);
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
            combine(seg, k, add, p.map(at), m.map(at));
        } else {
            let line = &x[plane + row * w..plane + (row + 1) * w];
            along_line(line, col, op, (k, add), seg);
        }
        done += len;
    }
}

/// `out += k D^H D x` for the elements `from..` of an item: each axis adds `x_i - x_j` over the
/// neighbours `j` the boundary gives `i`.
fn laplace((h, w): (usize, usize), neumann: bool, k: f32, x: &[C32], from: usize, out: &mut [C32]) {
    let mut done = 0;
    while done < out.len() {
        let e = from + done;
        let (plane, row, col) = (e / (h * w) * h * w, e / w % h, e % w);
        let len = (w - col).min(out.len() - done);
        let seg = &mut out[done..done + len];
        let line = &x[plane + row * w..plane + (row + 1) * w];
        let here = &line[col..col + len];
        let up = (!neumann || row > 0).then(|| (row + h - 1) % h);
        let down = (!neumann || row + 1 < h).then(|| (row + 1) % h);
        for r in [up, down].into_iter().flatten() {
            let other = &x[plane + r * w + col..plane + r * w + col + len];
            combine(seg, k, true, Some(here), Some(other));
        }
        // The two neighbours along the line, the edges apart.
        let (lo, hi) = (col.max(1), (col + len).min(w - 1));
        if lo < hi {
            let out = &mut seg[lo - col..hi - col];
            combine(
                out,
                k,
                true,
                Some(&line[lo..hi]),
                Some(&line[lo - 1..hi - 1]),
            );
            combine(
                out,
                k,
                true,
                Some(&line[lo..hi]),
                Some(&line[lo + 1..hi + 1]),
            );
        }
        for j in (col..col + len).filter(|&j| j < lo || j >= hi.max(lo)) {
            let left = (!neumann || j > 0).then(|| (j + w - 1) % w);
            let right = (!neumann || j + 1 < w).then(|| (j + 1) % w);
            for c in [left, right].into_iter().flatten() {
                seg[j - col] += (line[j] - line[c]) * k;
            }
        }
        done += len;
    }
}

/// Elements whose norms are held at once.
const BLOCK: usize = 256;

/// The group operation on the elements `run` of every component.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn group_run(parts: &mut [&mut [C32]], run: std::ops::Range<usize>, r: f64, op: Group) {
    let mut start = run.start;
    let mut held = [0.0f64; BLOCK];
    while start < run.end {
        let n = BLOCK.min(run.end - start);
        let g = &mut held[..n];
        g.fill(0.0);
        for part in parts.iter() {
            for (g, z) in g.iter_mut().zip(&part[start..start + n]) {
                let (re, im) = (f64::from(z.re), f64::from(z.im));
                *g += re * re + im * im;
            }
        }
        g.iter_mut().for_each(|v| *v = v.sqrt());
        let above = |g: &mut [f64]| {
            g.iter_mut()
                .for_each(|v| *v = if *v > r { 1.0 } else { 0.0 });
        };
        match op {
            Group::Soft => g
                .iter_mut()
                .for_each(|v| *v = if *v > r { 1.0 - r / *v } else { 0.0 }),
            Group::Clip => g
                .iter_mut()
                .for_each(|v| *v = if *v > r { r / *v } else { 1.0 }),
            Group::Hard => above(g),
            Group::Norm | Group::Count => {
                if op == Group::Count {
                    above(g);
                }
                for (z, &g) in parts[0][start..start + n].iter_mut().zip(g.iter()) {
                    *z = C32::new(g as f32, 0.0);
                }
                for part in parts.iter_mut().skip(1) {
                    part[start..start + n].fill(C32::default());
                }
                start += n;
                continue;
            }
        }
        for part in parts.iter_mut() {
            for (z, &f) in part[start..start + n].iter_mut().zip(g.iter()) {
                *z *= f as f32;
            }
        }
        start += n;
    }
}

/// The components of the elements `at..` of one item, outside `corner`.
fn shrink(
    parts: &mut [&mut [C32]],
    at: usize,
    r: f64,
    op: Group,
    (h, w): (usize, usize),
    c: Corner,
) {
    let n = parts[0].len();
    if c.0 == 0 || c.1 == 0 {
        return group_run(parts, 0..n, r, op);
    }
    // Line by line, past the corner's columns in its rows.
    let mut j = 0;
    while j < n {
        let p = (at + j) % (h * w);
        let end = (j + w - p % w).min(n);
        let skip = if p / w < c.0 {
            c.1.saturating_sub(p % w)
        } else {
            0
        };
        group_run(parts, (j + skip).min(end)..end, r, op);
        j = end;
    }
}

/// `v = f(v, p)` element by element, `p` 0 where there are no phasors.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn each_with<F: Fn(C32, C32) -> C32>(out: &mut [C32], p: Option<&[C32]>, f: F) {
    match p {
        Some(p) => out.iter_mut().zip(p).for_each(|(v, &p)| *v = f(*v, p)),
        None => out.iter_mut().for_each(|v| *v = f(*v, C32::default())),
    }
}

fn modulus(x: C32) -> f64 {
    let (re, im) = (f64::from(x.re), f64::from(x.im));
    (re * re + im * im).sqrt()
}

fn project(set: Set, p: Option<&[C32]>, x: &mut [C32]) {
    let real = |v: f32| C32::new(v, 0.0);
    let dot = |x: C32, p: C32| x.re * p.re + x.im * p.im;
    match set {
        Set::Real => each_with(x, p, |x, _| real(x.re)),
        Set::NonNeg => each_with(x, p, |x, _| real(if x.re < 0.0 { 0.0 } else { x.re })),
        Set::Phase => each_with(x, p, |x, p| p * dot(x, p)),
        Set::Demodulated => each_with(x, p, |x, p| real(dot(x, p))),
        Set::Angle => each_with(x, p, |x, _| {
            real(f64::from(x.im).atan2(f64::from(x.re)) as f32)
        }),
        Set::InverseRoot => each_with(x, p, |x, _| {
            real(if x.re > 0.0 { (1.0 / x.re).sqrt() } else { 0.0 })
        }),
        Set::Modulus => each_with(x, p, |x, p| p * modulus(x) as f32),
        Set::Phasor => each_with(x, p, |x, _| {
            let m = modulus(x);
            let at = |v: f32| (f64::from(v) / m) as f32;
            if m > 0.0 {
                C32::new(at(x.re), at(x.im))
            } else {
                real(1.0)
            }
        }),
    }
}

/// `v / max(|v|, floor peak)` of one plane, 0 where that is 0.
fn floor_plane(floor: f64, plane: &mut [C32]) {
    let low = floor * plane.iter().map(|&v| modulus(v)).fold(0.0, f64::max);
    for v in plane {
        let d = modulus(*v).max(low);
        let at = |x: f32| {
            if d > 0.0 {
                (f64::from(x) / d) as f32
            } else {
                0.0
            }
        };
        *v = C32::new(at(v.re), at(v.im));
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

    fn laplacian(
        &self,
        (h, w): (usize, usize),
        neumann: bool,
        a: Coef<Self::Scalars>,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()> {
        let (x, out) = (x.get(), out.get_mut()?);
        let n = self.per_item(x.len())?;
        if out.len() != x.len() || !n.is_multiple_of((h * w).max(1)) {
            return Err(Error::Value("laplacian: not two vectors of planes".into()));
        }
        let by: Vec<f64> = match a.s {
            Some(s) => s.get().iter().map(|v| v * a.k).collect(),
            None => vec![a.k; self.items()],
        };
        self.each(out, |i, at, chunk| {
            let start = at - i * n;
            let block = &x[i * n..(i + 1) * n];
            // k D^H D = k sum over the axes of D^H applied to D, taken in one pass a line.
            laplace((h, w), neumann, by[i] as f32, block, start, chunk);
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

    fn floored_phasors(
        &self,
        floor: f64,
        (h, w): (usize, usize),
        x: &mut Self::Vector,
    ) -> Result<()> {
        let x = x.get_mut()?;
        if !self.per_item(x.len())?.is_multiple_of((h * w).max(1)) {
            return Err(Error::Value(
                "floored phasors: not a vector of planes".into(),
            ));
        }
        let t = threads_for(std::mem::size_of_val(x), self.threads());
        let planes: Vec<_> = x.chunks_mut((h * w).max(1)).collect();
        try_for_each_owned(planes, t, |plane| {
            floor_plane(floor, plane);
            Ok(())
        })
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
            project(set, p.map(|p| &p[at..at + chunk.len()]), chunk)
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
