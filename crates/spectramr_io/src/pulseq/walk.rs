//! The running integral of the gradients of one repetition: k at every point and the b-tensor.

use super::played::sec;

/// `(t0, t1, g0, g1)`: a linear gradient piece in picoseconds and Hz/m.
pub(super) type Segment = (i64, i64, f64, f64);

/// The running integral over `points` (sorted, unique) from `t_exc`.
pub(super) struct Walk {
    pub k: Vec<[f64; 3]>,
    /// `4 pi^2 int k k^T dt` in s/mm^2 up to each point.
    pub b: Vec<[[f64; 3]; 3]>,
    /// `int k dt` up to each point (cycles s/m).
    pub m1: Vec<[f64; 3]>,
    pub before_flip: Option<[f64; 3]>,
}

pub(super) fn walk(points: &[i64], axes: &[Vec<Segment>; 3], flips: &[i64]) -> Walk {
    // Gauss-Legendre with 3 points: exact for the quartic |k|^2 of a linear gradient.
    const GL: [(f64, f64); 3] = [
        (0.112_701_665_379_258_31, 5.0 / 18.0),
        (0.5, 8.0 / 18.0),
        (0.887_298_334_620_741_7, 5.0 / 18.0),
    ];
    let scale = 4.0 * std::f64::consts::PI.powi(2) / 1e6;
    let mut out = Walk {
        k: vec![[0.0; 3]],
        b: vec![[[0.0; 3]; 3]],
        m1: vec![[0.0; 3]],
        before_flip: None,
    };
    let (mut k, mut b, mut m1) = ([0.0f64; 3], [[0.0f64; 3]; 3], [0.0f64; 3]);
    let mut at = [0usize; 3];
    for w in points.windows(2) {
        let (p, q) = (w[0], w[1]);
        let h = sec(q - p);
        let mut g = [(0.0, 0.0); 3];
        for axis in 0..3 {
            let list = &axes[axis];
            while at[axis] < list.len() && list[at[axis]].1 <= p {
                at[axis] += 1;
            }
            if let Some(&(t0, t1, g0, g1)) = list.get(at[axis])
                && t0 <= p
                && t1 >= q
            {
                let v = |t: i64| g0 + (g1 - g0) * ((t - t0) as f64 / (t1 - t0) as f64);
                g[axis] = (v(p), v(q));
            }
        }
        let k_at = |x: f64| -> [f64; 3] {
            std::array::from_fn(|a| k[a] + h * x * (g[a].0 + 0.5 * x * (g[a].1 - g[a].0)))
        };
        for (x, weight) in GL {
            let v = k_at(x);
            for i in 0..3 {
                m1[i] += weight * h * v[i];
                for j in 0..3 {
                    b[i][j] += scale * weight * h * v[i] * v[j];
                }
            }
        }
        k = k_at(1.0);
        if flips.contains(&q) {
            out.before_flip.get_or_insert(k);
            k = k.map(|v| -v);
        }
        out.k.push(k);
        out.b.push(b);
        out.m1.push(m1);
    }
    out
}
