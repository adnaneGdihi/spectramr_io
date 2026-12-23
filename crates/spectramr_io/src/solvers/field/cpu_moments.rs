//! The weighted moments of the monomials over a volume in one pass: the sums along a row are taken
//! once and shared by every moment, and each distinct moment is summed once.

use super::ops::products;
use super::{Dims, Exps, voxels};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::try_for_each_owned;
use crate::solvers::space::{C32, Lead};

/// Coordinate `q` of an axis of `n` samples on `[-1, 1]`.
pub(super) fn coord(q: usize, n: usize) -> f64 {
    if n < 2 {
        -1.0
    } else {
        -1.0 + 2.0 * q as f64 / (n - 1) as f64
    }
}

pub(super) struct Data<'a> {
    pub dims: Dims,
    pub w: &'a [f32],
    pub lead: Lead,
    pub x: &'a [C32],
    pub items: usize,
    pub threads: usize,
}

/// Per item, `sum r^2 m_i m_j` for `j <= i` row by row, then `sum r^2 m_i x`.
pub(super) fn sums(data: &Data, terms: &[Exps]) -> Result<Vec<Vec<f64>>> {
    let [d, h, w] = data.dims;
    let n = voxels(data.dims);
    let order = terms.iter().flatten().copied().max().unwrap_or(0) as usize;
    let top = 2 * order + 1;
    let table = |len: usize| -> Vec<f64> {
        (0..len)
            .flat_map(|q| (0..top).map(move |e| coord(q, len).powi(e as i32)))
            .collect()
    };
    let (zs, ys, xs) = (table(d), table(h), table(w));
    let (moments, of) = products(terms);
    let count = moments.len() + terms.len();
    // One partial sum per item and plane, added in order: the result ignores the thread count.
    let mut parts = vec![0.0; data.items * d * count];
    let planes: Vec<_> = parts.chunks_mut(count).enumerate().collect();
    try_for_each_owned(planes, data.threads, |(k, out)| {
        let (item, z) = (k / d, k % d);
        let (mut square, mut value) = (vec![0.0; top], vec![0.0; top]);
        for y in 0..h {
            let at = data.lead.at(item, z) * h * w + y * w;
            let x = &data.x[item * n + (z * h + y) * w..][..w];
            square.fill(0.0);
            value.fill(0.0);
            for (col, (&root, x)) in data.w[at..at + w].iter().zip(x).enumerate() {
                let r = f64::from(root) * f64::from(root);
                if r == 0.0 {
                    continue;
                }
                let rx = r * f64::from(x.re);
                for (e, &p) in xs[col * top..][..top].iter().enumerate() {
                    square[e] += r * p;
                    value[e] += rx * p;
                }
            }
            let (z, y) = (&zs[z * top..][..top], &ys[y * top..][..top]);
            let (g, c) = out.split_at_mut(moments.len());
            for (o, m) in g.iter_mut().zip(&moments) {
                *o += z[m[0] as usize] * y[m[1] as usize] * square[m[2] as usize];
            }
            for (o, t) in c.iter_mut().zip(terms) {
                *o += z[t[0] as usize] * y[t[1] as usize] * value[t[2] as usize];
            }
        }
        Ok::<_, Error>(())
    })?;
    Ok(parts
        .chunks(d * count)
        .map(|item| {
            let mut total = vec![0.0; count];
            for plane in item.chunks(count) {
                total.iter_mut().zip(plane).for_each(|(t, p)| *t += p);
            }
            let (g, c) = total.split_at(moments.len());
            of.iter().map(|&k| g[k]).chain(c.iter().copied()).collect()
        })
        .collect())
}
