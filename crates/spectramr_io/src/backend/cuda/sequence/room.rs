//! The workspace of the matrix products (`lines.rs`), and with it how many cells a play takes at a time. The
//! coils times a waveform are made anew for every window of lines, so a play whose lines outgrow the
//! window goes through its cells in shares small enough for all, or most, lines at once.

use super::waves::Lines;
use crate::backend::cuda::runtime::common::aligned;
use crate::backend::cuda::runtime::cublas;
use crate::kernels::sequence::{Graph, Poses};
use crate::pulseq::Program;

/// Bytes of a complex128.
pub(super) const VALUE: usize = 16;
/// Bounds on the lines and on the coils times waveform held at once, in bytes.
const LINE_BYTES: usize = 128 << 20;
const BASIS_BYTES: usize = 256 << 20;
/// The fewest cells of a share: with fewer the launches cost more than they save.
const SHARE: usize = 1 << 15;

/// The sizes of the regions of the workspace.
#[derive(Clone, Copy)]
pub struct Room {
    pub window: usize,
    /// Rows, coils times samples, of the basis.
    pub rows: usize,
    /// The most cells of a share.
    pub occupied: usize,
    pub lines: usize,
    /// Bytes for the samples that the shares add up in; 0 where one holds all cells.
    pub total_bytes: usize,
}

/// Device addresses of the workspace's regions.
pub struct At {
    pub line: u64,
    pub basis: u64,
    pub sums: u64,
    pub table: u64,
    pub seen: u64,
    pub blas: u64,
    /// complex128 `(coil, sample)`; 0 where the sums go into the output at once.
    pub total: u64,
    pub end: u64,
}

impl Room {
    pub fn at(&self, base: u64) -> At {
        let line = base;
        let basis = line + aligned(self.window * self.occupied * VALUE) as u64;
        let sums = basis + aligned(self.rows * self.occupied * VALUE) as u64;
        let table = sums + aligned(self.rows * self.window * VALUE) as u64;
        let seen = table + aligned(self.lines * 8) as u64;
        let blas = seen + aligned(self.occupied * 8) as u64;
        let behind = blas + cublas::WORK_BYTES as u64;
        At {
            line,
            basis,
            sums,
            table,
            seen,
            blas,
            total: if self.total_bytes == 0 { 0 } else { behind },
            end: behind + self.total_bytes as u64,
        }
    }

    fn of(p: &Program, g: &Graph, n_coils: usize, occupied: usize) -> Self {
        let (lines, longest) = sizes(p, g);
        let fit = |bytes: usize, by: usize, most: usize| {
            (bytes / (VALUE * by.max(1))).clamp(1, most.max(1))
        };
        let rows = fit(BASIS_BYTES, occupied, n_coils * longest);
        // The lines and their sums, one per row and line, each stay within LINE_BYTES.
        Room {
            window: fit(LINE_BYTES, occupied.max(rows), lines),
            rows,
            occupied,
            lines,
            total_bytes: 0,
        }
    }
}

/// The most lines a play may have, and samples of a segment.
fn sizes(p: &Program, g: &Graph) -> (usize, usize) {
    let seen = p.readouts.iter().zip(&g.seen);
    let lines = seen.map(|(r, s)| r.segments.len() * s.len()).sum();
    let all = p.readouts.iter().flat_map(|r| &r.segments);
    let longest = all.map(|s| s.end - s.first).max();
    (lines, longest.unwrap_or(1))
}

/// The workspace of a play of `occupied` cells: for all of them at once, unless shares halve at least how
/// often a basis is made.
pub fn plan(
    p: &Program,
    g: &Graph,
    motion: &Poses,
    concomitant: bool,
    n_coils: usize,
    occupied: usize,
) -> Room {
    let whole = Room::of(p, g, n_coils, occupied);
    let least = (LINE_BYTES / (VALUE * whole.lines.max(1))).max(SHARE);
    if whole.window >= whole.lines || least >= occupied {
        return whole;
    }
    let all_rows = n_coils * sizes(p, g).1;
    let bases = |room: Room| {
        let lines = Lines::of(p, g, motion, None, room.window, (concomitant, false));
        lines.bases(room.rows >= all_rows)
    };
    let part = Room {
        total_bytes: n_coils * p.samples() * VALUE,
        ..Room::of(p, g, n_coils, least)
    };
    match 2 * bases(part) <= bases(whole) {
        true => part,
        false => whole,
    }
}

#[cfg(test)]
mod tests {
    use super::super::waves::tests::play;
    use super::*;

    #[test]
    fn cells_come_in_shares_where_lines_of_one_waveform_outgrow_the_window() {
        let of = |reads: &[(f64, f64)], occupied| {
            let (p, g) = play(reads);
            let room = plan(&p, &g, &Poses::default(), false, 4, occupied);
            assert_eq!(room.total_bytes > 0, room.occupied < occupied);
            room.occupied
        };
        // Two coherences a readout: 512 lines, of which 16 thousand cells fit into the workspace.
        let lines: Vec<_> = (0..256).map(|i| (f64::from(i), 4.0)).collect();
        assert_eq!(of(&lines, 800_000), SHARE);
        assert_eq!(of(&lines[..64], 800_000), LINE_BYTES / VALUE / 128);
        assert_eq!(of(&lines, 16_000), 16_000);
        // Few lines, or a waveform for each: a share would make as many bases.
        assert_eq!(of(&lines[..4], 800_000), 800_000);
        let own: Vec<_> = (0..256).map(|i| (0.0, 1.0 + f64::from(i))).collect();
        assert_eq!(of(&own, 800_000), 800_000);
    }
}
