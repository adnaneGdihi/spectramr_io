//! The maximum spanning forest of a graph on voxels, with a whole number on every edge: joining the
//! strongest pairs first leaves each voxel a sum of those numbers along the only path to its root.
//! `dixon_two_point` counts exchanged candidates in it, the unwrapping whole turns.
//!
//! No two keys are equal, so the forest is unique, and `backend/cuda/solvers/forest.cuh` finds the
//! same one in Boruvka's rounds. The root of a tree may differ, and with it the sums by one number
//! per tree.

use super::space::C32;

/// 2^32 / golden ratio, odd: equal strengths are ordered at random, so chains stay short.
const MIX: u32 = 0x9E37_79B1;
/// Its inverse modulo 2^32.
const UNMIX: u32 = 0x0E8B_2F51;

/// The key of pair `edge`, ordered by `strength` first.
#[inline(always)]
pub fn key(strength: u32, edge: u32) -> u64 {
    (u64::from(strength) << 32) | u64::from(edge.wrapping_mul(MIX))
}

/// The parent of a voxel and the voxel's number less its parent's.
type Up = (u32, i32);

/// The root of `v` and the number of `v` less the root's; the path is then straight.
fn find(up: &mut [Up], v: usize) -> (usize, i32) {
    let (mut root, mut sum) = (v, 0i32);
    while up[root].0 as usize != root {
        sum = sum.wrapping_add(up[root].1);
        root = up[root].0 as usize;
    }
    let (mut at, mut left) = (v, sum);
    while up[at].0 as usize != root {
        let (next, step) = up[at];
        up[at] = (root as u32, left);
        left = left.wrapping_sub(step);
        at = next as usize;
    }
    (root, sum)
}

/// The root and the number of each of `out`'s voxels, as the bits of a complex64. `ends` names the
/// voxels `(a, b)` of an edge of `keys` and `turn` the number of `b` less that of `a`.
pub fn join(
    mut keys: Vec<u64>,
    ends: impl Fn(u32) -> (usize, usize),
    turn: impl Fn(usize, usize) -> i32,
    out: &mut [C32],
) {
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let mut up: Vec<Up> = (0..out.len() as u32).map(|v| (v, 0)).collect();
    for k in keys {
        let (a, b) = ends((k as u32).wrapping_mul(UNMIX));
        let ((ra, oa), (rb, ob)) = (find(&mut up, a), find(&mut up, b));
        if ra != rb {
            let step = oa.wrapping_add(turn(a, b)).wrapping_sub(ob);
            if ra < rb {
                up[rb] = (ra as u32, step);
            } else {
                up[ra] = (rb as u32, step.wrapping_neg());
            }
        }
    }
    for (v, o) in out.iter_mut().enumerate() {
        let (root, sum) = find(&mut up, v);
        // Bits, not numbers.
        *o = C32::new(f32::from_bits(root as u32), f32::from_bits(sum as u32));
    }
}

/// The root and the number of voxel `v` of [`join`]'s output.
#[inline(always)]
pub fn of(forest: &[C32], v: usize) -> (usize, i32) {
    let f = forest[v];
    (f.re.to_bits() as usize, f.im.to_bits() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two trees; the weak edge that would close a loop with another sum is left out.
    #[test]
    fn numbers_add_up_along_the_strong_edges() {
        let edges = [
            (1, 0, 2, 9),
            (2, 3, -5, 8),
            (0, 2, 7, 7),
            (0, 3, 100, 1),
            (4, 5, 1, 3),
        ];
        let keys = (0..).zip(&edges).map(|(e, d)| key(d.3, e)).collect();
        let mut out = vec![C32::default(); 6];
        let turn = |a, b| edges.iter().find(|e| (e.0, e.1) == (a, b)).unwrap().2;
        join(
            keys,
            |e| (edges[e as usize].0, edges[e as usize].1),
            turn,
            &mut out,
        );
        let got: Vec<_> = (0..6).map(|v| of(&out, v)).collect();
        assert_eq!(got, [(0, 0), (0, -2), (0, 7), (0, 2), (4, 0), (4, 1)]);
        assert_eq!(MIX.wrapping_mul(UNMIX), 1);
    }
}
