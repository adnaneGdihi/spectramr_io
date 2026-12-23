//! How far a k-t mask is from the interleaved lattice of k-t BLAST: every frame samples each
//! `R`-th line from an offset that changes over the frames. Lines around the centre that every
//! frame samples (training lines) do not count.

use crate::solvers::measure::{Lines, lines, profiles};
use crate::solvers::meta::{Limit, Look, QualityReq};

/// Its aliases lie in the corner of x-f space farthest from the image's static part, which is
/// where a weight from training data tells them apart.
pub const KT_LATTICE: QualityReq =
    QualityReq::new("off_kt_lattice", Limit::AtMost(0.0), |l: &Look| {
        off(l.mask, l.frames, l.plane)
    });

/// The share of the lines that break the best lattice; 1 without interleaving or for a mask that
/// is not one of lines.
fn off(mask: &[f32], frames: usize, plane: (usize, usize)) -> f64 {
    let along = |p: Lines| profiles(mask, plane, p);
    let Some((lines, n)) = lines(mask, plane).map(along) else {
        return 1.0;
    };
    let every = |q: usize| lines.iter().skip(q).step_by(n).all(|v| *v != 0.0);
    if (0..n).all(every) {
        return 0.0;
    }
    let mut band = n / 2..n / 2;
    while band.start > 0 && every(band.start - 1) {
        band.start -= 1;
    }
    while band.end < n && every(band.end) {
        band.end += 1;
    }
    let outside: Vec<usize> = (0..n).filter(|q| !band.contains(q)).collect();
    // The lines of a frame that break period `r` at its best offset, and that offset.
    let frame = |f: usize, r: usize| {
        let (mut class, mut hit) = (vec![0; r], vec![0; r]);
        for &q in &outside {
            class[q % r] += 1;
            hit[q % r] += usize::from(lines[f * n + q] != 0.0);
        }
        let on: usize = hit.iter().sum();
        let broken = |o: usize| (on - hit[o]) + (class[o] - hit[o]);
        (0..r).map(|o| (broken(o), o)).min().unwrap_or((n, 0))
    };
    let share = |r: usize| {
        let found: Vec<(usize, usize)> = (0..frames).map(|f| frame(f, r)).collect();
        if found.iter().all(|f| f.1 == found[0].1) {
            return 1.0;
        }
        let broken: usize = found.iter().map(|f| f.0).sum();
        broken as f64 / (outside.len() * frames) as f64
    };
    (2..=n / 2).map(share).fold(1.0, f64::min)
}

#[cfg(test)]
mod tests {
    use super::off;

    const N: usize = 24;

    /// `(4, 2, N)`: every third line from `offset(frame)`, and the lines of `centre` in all.
    fn mask(offset: impl Fn(usize) -> usize, centre: std::ops::Range<usize>) -> Vec<f32> {
        let on = |e: usize| {
            let (f, q) = (e / (2 * N), e % N);
            q % 3 == offset(f) || centre.contains(&q)
        };
        (0..8 * N).map(|e| f32::from(u8::from(on(e)))).collect()
    }

    #[test]
    fn an_interleaved_lattice_passes_with_and_without_training_lines() {
        for centre in [0..0, 9..15] {
            assert_eq!(off(&mask(|f| f % 3, centre), 4, (2, N)), 0.0);
        }
        assert_eq!(off(&[1.0; 8 * N], 4, (2, N)), 0.0);
    }

    #[test]
    fn a_fixed_offset_a_broken_line_and_a_point_mask_do_not() {
        assert_eq!(off(&mask(|_| 1, 9..15), 4, (2, N)), 1.0);
        let mut m = mask(|f| f % 3, 0..0);
        m[1] = 1.0;
        assert_eq!(off(&m, 4, (2, N)), 1.0, "one row differs: no line mask");
        m[N + 1] = 1.0;
        assert!((off(&m, 4, (2, N)) - 1.0 / (4 * N) as f64).abs() < 1e-12);
    }
}
