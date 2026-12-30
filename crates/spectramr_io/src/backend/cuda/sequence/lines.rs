//! The readouts of a play as matrix products (`lines.cu`): the workspace and the launches.

use super::room::{At, Room, VALUE};
use super::waves::{Line, Lines};
use super::{BLOCK, Frame};
use crate::backend::cuda::runtime::common::{grid_checked, u};
use crate::backend::cuda::runtime::cublas;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::kernels::sequence::Graph;
use crate::pulseq::Program;
use std::f64::consts::FRAC_PI_2;

/// Bytes of the workspace of [`Sums`] for shares of `share` of the `occupied` cells, and behind it the
/// sums over the shares.
pub fn work_bytes(p: &Program, g: &Graph, n_coils: usize, share: usize, occupied: usize) -> usize {
    let total = match share < occupied {
        true => total_bytes(p, n_coils),
        false => 0,
    };
    Room::of(p, g, n_coils, share).at(0).end as usize + total
}

pub fn total_bytes(p: &Program, n_coils: usize) -> usize {
    n_coils * p.samples() * VALUE
}

/// The lines of a play on the device: written one by one as the amplitudes pass, summed by window.
pub struct Sums<'a> {
    f: &'a Frame<'a>,
    g: &'a Graph,
    lines: &'a Lines,
    room: Room,
    at: At,
    /// Lines written, and the waveform and row the basis holds where one pass makes all of it.
    done: usize,
    basis: Option<usize>,
}

impl<'a> Sums<'a> {
    /// `lines` are cut into the windows of `room`, which has space for the cells of `f`.
    pub fn new(f: &'a Frame<'a>, g: &'a Graph, room: Room, lines: &'a Lines) -> Result<Self> {
        let at = room.at(f.b.work);
        // By window and slot, the order the GEMMs leave the sums in.
        let mut rows = vec![[0i32; 2]; lines.all.len()];
        for (i, l) in lines.all.iter().enumerate() {
            rows[i / room.window * room.window + l.slot] = [l.row as i32, l.first as i32];
        }
        if !rows.is_empty() {
            f.l.upload(at.table, &rows)?;
        }
        Ok(Self {
            f,
            g,
            lines,
            room,
            at,
            done: 0,
            basis: None,
        })
    }

    /// Where the amplitudes of the next line go, complex64 `(occupied,)`.
    pub fn next(&self) -> Arg {
        Arg::P(self.at.seen)
    }

    /// The amplitudes of the next line are there: its phase and decay, and the window if it is full.
    pub fn written(&mut self) -> Result<()> {
        let (f, line) = (self.f, self.lines.all[self.done]);
        let r = &f.p.readouts[line.readout];
        let (s, seen) = (
            &r.segments[line.segment],
            &self.g.seen[line.readout][line.seen],
        );
        let [_, t2, pd, adc, ppm, _, _] = f.b.maps.map(Arg::P);
        let at = self.at.line + (line.slot * f.b.occupied * VALUE) as u64;
        let mut a = vec![
            Arg::P(at),
            self.next(),
            Arg::P(f.b.at),
            u(f.b.occupied),
            t2,
            pd,
            adc,
            ppm,
            f.block(f.b.maps[5], line.pose, 4),
            Arg::P(f.b.cycles),
            f.samples(line.row),
            u(f.cells()),
            Arg::D(seen.tau),
            Arg::D(seen.b),
            Arg::D(s.mid_s),
        ];
        a.extend(s.grad.map(Arg::D));
        a.extend([
            Arg::D(FRAC_PI_2 - r.phase_rad),
            Arg::P(f.b.place),
            f.pose(line.pose),
            f.warp(line.pose),
        ]);
        a.extend(seen.bt.map(Arg::D));
        f.l.run("sq_line", grid_checked(f.b.occupied)?, BLOCK, &mut a)?;
        self.done += 1;
        if self.done == self.lines.all.len() || self.done.is_multiple_of(self.lines.window) {
            self.window()?;
        }
        Ok(())
    }

    /// Sums the lines written since the last window.
    fn window(&mut self) -> Result<()> {
        let from = (self.done - 1) / self.lines.window * self.lines.window;
        for run in self.lines.runs(from, self.done, |l| (l.like, 0)) {
            let (line, most) = (run[0], self.room.rows);
            let coils = (most / line.count).clamp(1, self.f.n_coils);
            let samples = most.min(line.count);
            let whole = coils == self.f.n_coils && samples == line.count;
            for c in (0..self.f.n_coils).step_by(coils) {
                for m in (0..line.count).step_by(samples) {
                    let tile = (
                        c,
                        coils.min(self.f.n_coils - c),
                        m,
                        samples.min(line.count - m),
                    );
                    if self.basis != Some(line.like) {
                        self.fill(&line, tile)?;
                    }
                    self.basis = whole.then_some(line.like);
                    self.multiply(from, &run, tile)?;
                }
            }
        }
        Ok(())
    }

    /// The coils times the waveform of `line` for `tile`, `(coil, coils, sample, samples)`.
    fn fill(&self, line: &Line, (c, nc, m, count): (usize, usize, usize, usize)) -> Result<()> {
        let f = self.f;
        let s = &f.p.readouts[line.readout].segments[line.segment];
        let [_, t2, _, _, ppm, _, _] = f.b.maps.map(Arg::P);
        let threads = f.b.occupied * count;
        let mut a = vec![
            Arg::P(self.at.basis),
            Arg::P(f.b.at),
            u(f.b.occupied),
            t2,
            ppm,
            f.block(f.b.maps[5], line.pose, 4),
            Arg::P(f.b.t2_prime),
            f.block(f.b.coils, line.pose * f.n_coils, 8),
            f.samples(line.row),
            u(f.cells()),
            u(c),
            u(nc),
            u(m),
            u(count),
            u(threads),
            Arg::D(self.g.seen[line.readout][line.seen].tau),
        ];
        a.extend(s.grad.map(Arg::D));
        a.extend([
            Arg::P(f.b.place),
            f.pose(line.pose),
            f.warp(line.pose),
            Arg::P(f.b.spread),
        ]);
        f.l.run("sq_basis", grid_checked(threads)?, BLOCK, &mut a)
    }

    /// The product of the basis with the lines `run`, added to the output.
    fn multiply(
        &self,
        from: usize,
        run: &[Line],
        (c, nc, m, count): (usize, usize, usize, usize),
    ) -> Result<()> {
        let (f, n, rows) = (self.f, self.f.b.occupied, nc * count);
        let line = self.at.line + (run[0].slot * n * VALUE) as u64;
        let sums = |l: &Line| self.at.sums + ((l.slot - run[0].slot) * rows * VALUE) as u64;
        cublas::zgemm(
            (f.l, f.device),
            (rows, run.len(), n),
            (1.0, 0.0),
            (self.at.basis, rows, false),
            (line, n, false),
            (self.at.sums, rows),
            self.at.blas,
        )?;
        for same in run.chunk_by(|a, b| a.seen == b.seen) {
            let table = self.at.table + ((from + same[0].slot) * 8) as u64;
            let mut a = [
                Arg::P(sums(&same[0])),
                Arg::P(f.b.samples),
                Arg::P(table),
                Arg::P(f.b.out),
                Arg::P(f.b.total),
                u(same.len()),
                u(c),
                u(nc),
                u(m),
                u(count),
                u(f.p.samples()),
                Arg::D(f.grid.scale()),
                Arg::D(f.mirror),
            ];
            let threads = same.len() * rows;
            f.l.run("sq_put", grid_checked(threads)?, BLOCK, &mut a)?;
        }
        Ok(())
    }
}
