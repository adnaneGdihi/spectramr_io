//! Which lines of a play share a waveform, so that one GEMM sums them (`lines.rs`).

use crate::kernels::sequence::{Graph, Poses, Seen};
use crate::pulseq::{Program, Readout, Segment};

/// Waveforms closer than this are one: cycles/m, seconds and Hz/m. A quarter metre from the
/// isocentre, 10 kHz off resonance and over 0.1 s, they put 3e-9, 1e-9 and 3e-9 cycles wrong.
const SAME_K: f64 = 1e-8;
const SAME_T: f64 = 1e-13;
const SAME_G: f64 = 1e-7;

/// One coherence in one segment of one readout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub readout: usize,
    pub segment: usize,
    pub seen: usize,
    /// Its first row of `samples`, its first sample of the output and its samples.
    pub row: usize,
    pub first: usize,
    pub count: usize,
    pub pose: usize,
    /// The first line, in play order, of equal waveform and pose.
    pub like: usize,
    /// Its place among the lines of its window.
    pub slot: usize,
}

/// The lines in play order, `window` of them at a time.
pub struct Lines {
    pub all: Vec<Line>,
    pub window: usize,
}

/// What tells the waveforms of two lines apart.
struct Wave<'a> {
    r: &'a Readout,
    s: &'a Segment,
    seen: &'a Seen,
    pose: usize,
}

impl Wave<'_> {
    /// `field`: the gradients enter by the concomitant field; `echo`: so does the distance of the
    /// samples from the echo, by T2' or a spread of the field.
    fn same(&self, o: &Wave<'_>, field: bool, echo: bool) -> bool {
        let count = self.s.end - self.s.first;
        let step = |w: &Wave<'_>, m: usize| {
            let (a, b) = (w.s.first, w.s.first + m);
            let dq: [f64; 3] = std::array::from_fn(|i| w.r.q[b][i] - w.r.q[a][i]);
            (dq, w.r.t_s[b] - w.r.t_s[a])
        };
        let echo_at = |w: &Wave<'_>| w.seen.tau + w.r.t_s[w.s.first];
        let near =
            |a: &[f64; 3], b: &[f64; 3], by| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= by);
        self.pose == o.pose
            && count == o.s.end - o.s.first
            && (!field || near(&self.s.grad, &o.s.grad, SAME_G))
            && (!echo || (echo_at(self) - echo_at(o)).abs() <= SAME_T)
            && (0..count).all(|m| {
                let ((qa, ta), (qb, tb)) = (step(self, m), step(o, m));
                (ta - tb).abs() <= SAME_T && near(&qa, &qb, SAME_K)
            })
    }
}

impl Lines {
    /// The lines of the readouts `taken`; `field` and `echo` as in [`Wave::same`].
    pub fn of(
        p: &Program,
        g: &Graph,
        poses: &Poses,
        taken: Option<&[bool]>,
        window: usize,
        (field, echo): (bool, bool),
    ) -> Self {
        let mut all: Vec<Line> = Vec::new();
        let (mut row, mut first) = (0, 0);
        // One line stands for each waveform of the window at hand, or of the last one.
        let mut kinds: Vec<usize> = Vec::new();
        let wave = |l: &Line| Wave {
            r: &p.readouts[l.readout],
            s: &p.readouts[l.readout].segments[l.segment],
            seen: &g.seen[l.readout][l.seen],
            pose: l.pose,
        };
        for (i, r) in p.readouts.iter().enumerate() {
            let pose = poses.of(&p.periods[r.period]).unwrap_or(0);
            let (ns, take) = (r.t_s.len(), taken.is_none_or(|t| t[i]));
            for (segment, s) in r.segments.iter().enumerate().filter(|_| take) {
                for seen in 0..g.seen[i].len() {
                    let at = all.len();
                    if at.is_multiple_of(window) && kinds.len() > 1 {
                        kinds.drain(..kinds.len() - 1);
                    }
                    let mut line = Line {
                        readout: i,
                        segment,
                        seen,
                        row: row + seen * ns + s.first,
                        first: first + s.first,
                        count: s.end - s.first,
                        pose,
                        like: at,
                        slot: 0,
                    };
                    let known = kinds
                        .iter()
                        .find(|&&k| wave(&all[k]).same(&wave(&line), field, echo));
                    match known {
                        Some(&k) => line.like = k,
                        None => kinds.push(at),
                    }
                    all.push(line);
                }
            }
            row += g.seen[i].len() * ns;
            first += ns;
        }
        // In a window, the lines of one waveform lie side by side, and in those the coherences of one
        // rank: no two lines of such a run share a sample.
        for part in all.chunks_mut(window) {
            let mut order: Vec<usize> = (0..part.len()).collect();
            order.sort_by_key(|&i| (part[i].like, part[i].seen, i));
            for (slot, i) in order.into_iter().enumerate() {
                part[i].slot = slot;
            }
        }
        Self { all, window }
    }

    /// How often the coils times a waveform are made. `kept`: those of one window serve the next.
    pub fn bases(&self, kept: bool) -> usize {
        let (mut made, mut held) = (0, None);
        for from in (0..self.all.len()).step_by(self.window) {
            let to = (from + self.window).min(self.all.len());
            for run in self.runs(from, to, |l| (l.like, 0)) {
                made += usize::from(!kept || held != Some(run[0].like));
                held = Some(run[0].like);
            }
        }
        made
    }

    /// The runs of equal `key` of the lines `from..to` in the order of their slots.
    pub fn runs(
        &self,
        from: usize,
        to: usize,
        key: impl Fn(&Line) -> (usize, usize),
    ) -> Vec<Vec<Line>> {
        let mut part = self.all[from..to].to_vec();
        part.sort_by_key(|l| l.slot);
        part.chunk_by(|a, b| key(a) == key(b))
            .map(<[Line]>::to_vec)
            .collect()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::pulseq::Period;

    /// Readouts of eight samples in a period each: `blip` cycles/m of y ahead of an x gradient of
    /// `step` cycles/m a sample, two coherences each.
    pub fn play(reads: &[(f64, f64)]) -> (Program, Graph) {
        let (mut p, mut g) = (Program::default(), Graph::default());
        for (i, &(blip, step)) in reads.iter().enumerate() {
            p.periods.push(Period {
                excitation: i,
                flip_deg: 10.0,
                phase_rad: 0.0,
                dt_s: 0.01,
                spoiled: false,
                q: [0.0; 3],
                m1: [0.0; 3],
                b: 0.0,
                bt: [0.0; 6],
                nodes: Vec::new(),
                readouts: i..i + 1,
            });
            let segment = Segment {
                first: 0,
                end: 8,
                nodes: 0,
                mid_s: 0.0,
                grad: [step, 0.0, 0.0],
            };
            p.readouts.push(Readout {
                period: i,
                dwell_s: 1e-5,
                phase_rad: 0.0,
                t_s: (0..8).map(|m| 0.002 + 1e-5 * f64::from(m)).collect(),
                q: (0..8).map(|m| [step * f64::from(m), blip, 0.0]).collect(),
                m1: [0.0; 3],
                b: 0.0,
                bt: [0.0; 6],
                segments: vec![segment],
            });
            let seen = |tau| Seen {
                state: 0,
                from: 0,
                k: [0.0; 3],
                own: [0.0; 3],
                tau,
                b: 0.0,
                bt: [0.0; 6],
            };
            g.seen.push(vec![seen(0.0), seen(0.01 * i as f64)]);
        }
        (p, g)
    }

    fn likes(l: &Lines) -> Vec<usize> {
        l.all.iter().map(|l| l.like).collect()
    }

    #[test]
    fn lines_that_differ_by_their_first_sample_share_a_waveform() {
        let (p, g) = play(&[(0.0, 4.0), (30.0, 4.0), (60.0, -4.0), (90.0, 4.0)]);
        let of = |window, with| Lines::of(&p, &g, &Poses::default(), None, window, with);
        assert_eq!(likes(&of(8, (false, false))), [0, 0, 0, 0, 4, 4, 0, 0]);
        // The distance from the echo tells the second coherences apart, and only those.
        assert_eq!(likes(&of(8, (false, true))), [0, 0, 0, 3, 4, 5, 0, 7]);
        assert_eq!(
            [true, false].map(|kept| of(8, (false, false)).bases(kept)),
            [2, 2]
        );
        assert_eq!(
            [true, false].map(|kept| of(3, (false, false)).bases(kept)),
            [3, 4]
        );
        // A new window keeps the last waveform only.
        assert_eq!(likes(&of(3, (false, false))), [0, 0, 0, 0, 4, 4, 6, 6]);
        let taken = Lines::of(
            &p,
            &g,
            &Poses::default(),
            Some(&[false, true, false, true]),
            8,
            (false, false),
        );
        let rows: Vec<_> = taken.all.iter().map(|l| (l.row, l.first)).collect();
        assert_eq!(rows, [(16, 8), (24, 8), (48, 24), (56, 24)]);
    }

    #[test]
    fn a_step_above_the_tolerance_is_another_waveform() {
        let (p, g) = play(&[(0.0, 4.0), (0.0, 4.0 + 1e-10), (0.0, 4.0 + 1e-8)]);
        let l = Lines::of(&p, &g, &Poses::default(), None, 8, (false, false));
        assert_eq!(likes(&l), [0, 0, 0, 0, 4, 4]);
    }

    #[test]
    fn no_two_lines_of_a_rank_in_a_run_share_a_sample() {
        let (p, g) = play(&[(0.0, 4.0), (30.0, 4.0), (60.0, -4.0), (90.0, 4.0)]);
        let l = Lines::of(&p, &g, &Poses::default(), None, 8, (false, false));
        let runs = l.runs(0, 8, |l| (l.like, l.seen));
        assert_eq!(runs.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 1, 1]);
        let mut slots: Vec<usize> = runs.iter().flatten().map(|l| l.slot).collect();
        assert!(slots.is_sorted());
        slots.dedup();
        assert_eq!(slots.len(), 8);
        for run in runs {
            let mut firsts: Vec<_> = run.iter().map(|l| l.first).collect();
            firsts.dedup();
            assert_eq!(firsts.len(), run.len());
        }
    }
}
