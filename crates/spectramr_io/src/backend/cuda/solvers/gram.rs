//! `Space::gram` on CUDA: `gram.cu`'s fused kernels, compiled for the usual lengths; any other goes
//! through expand, cuFFT and combine.
//!
//! A weight plane constant along one axis needs the DFT pair along the other alone, and one kernel
//! does the whole operator a line at a time: the maps are read and the image written, nothing else
//! touches device memory. Other planes take three kernels over the coil images. The kinds are read
//! once, in setup.

use super::{Arg, BLOCK, CudaSpace, DevVector, DevWeights, Module, lead, same, u};
use crate::core::error::Result;
use crate::solvers::space::{C32, Coils, Lead, Space};

#[cfg(test)]
use crate::backend::cuda::precision_tests::Row;

/// `gram.cu` for one length: its radices, one per 5 bits with the first stage lowest, and the lines
/// per block.
macro_rules! gram {
    ($n:literal, $stages:literal, $lines:literal) => {
        Module {
            name: concat!("solvers_gram_", $n, ".cu"),
            source: concat!(
                "#define GR_N ",
                $n,
                "u\n#define GR_STAGES ",
                $stages,
                "u\n#define GR_LINES ",
                $lines,
                "u\n",
                include_str!("common.cuh"),
                include_str!("lead.cuh"),
                include_str!("dft.cuh"),
                include_str!("gram.cu")
            ),
            kernels: &[
                "sv_gram_line",
                "sv_gram_turned",
                "sv_gram_in",
                "sv_gram_mid",
                "sv_gram_out",
            ],
        }
    };
}

static G128: Module = gram!(128, 272, 8);
static G160: Module = gram!(160, 336, 8);
static G192: Module = gram!(192, 3336, 4);
static G224: Module = gram!(224, 4328, 4);
static G240: Module = gram!(240, 5320, 4);
static G256: Module = gram!(256, 528, 4);
static G288: Module = gram!(288, 6344, 4);
static G320: Module = gram!(320, 5384, 4);
static G384: Module = gram!(384, 6408, 4);
static G400: Module = gram!(400, 4426, 2);
static G448: Module = gram!(448, 7432, 4);
static G480: Module = gram!(480, 6410, 2);
static G512: Module = gram!(512, 8456, 4);
static G640: Module = gram!(640, 8458, 2);

/// A DFT length with kernels of its own.
struct Length {
    n: usize,
    /// Lines per block.
    lines: usize,
    module: &'static Module,
}

const fn of(n: usize, lines: usize, module: &'static Module) -> Length {
    Length { n, lines, module }
}

/// The usual matrix sizes. Each is compiled when it is first used.
static LENGTHS: [Length; 14] = [
    of(128, 8, &G128),
    of(160, 8, &G160),
    of(192, 4, &G192),
    of(224, 4, &G224),
    of(240, 4, &G240),
    of(256, 4, &G256),
    of(288, 4, &G288),
    of(320, 4, &G320),
    of(384, 4, &G384),
    of(400, 2, &G400),
    of(448, 4, &G448),
    of(480, 2, &G480),
    of(512, 4, &G512),
    of(640, 2, &G640),
];

#[cfg(test)]
pub(super) const MODULES: &[&Module] = &[
    &G128, &G160, &G192, &G224, &G240, &G256, &G288, &G320, &G384, &G400, &G448, &G480, &G512,
    &G640,
];
#[cfg(test)]
pub(super) const PRECISION: &[Row] = &[];

fn length(n: usize) -> Option<&'static Length> {
    LENGTHS.iter().find(|l| l.n == n)
}

const ROWS: usize = 0;
const COLS: usize = 1;
const FULL: usize = 2;
/// Map sets the kernels take (`GR_SETS`).
const SETS: usize = 2;

/// What [`Space::gram`] needs besides the weights in the DFT's order.
pub(super) struct Gram {
    /// Of `H` and `W`; `None` for one that goes through cuFFT.
    h: Option<&'static Length>,
    w: Option<&'static Length>,
    /// `exp(-2 pi i k / n)` for `H`, then `W`.
    twiddles: DevWeights,
    /// The kind of each weight plane.
    kinds: DevWeights,
    /// Which kinds occur; none while measuring.
    any: [bool; 3],
    /// Whether each plane has all rows alike, and all columns.
    alike: Vec<[bool; 2]>,
    /// A phase `(sets, n)` of each set's transform along the one axis `any` names; only the planes
    /// of that kind are done.
    turns: Option<DevWeights>,
}

impl CudaSpace {
    /// The plan for `planes` weight planes in the DFT's order. It waits for the device once.
    pub(super) fn gram_plan(
        &self,
        w: &DevWeights,
        (h, wd): (usize, usize),
        planes: usize,
    ) -> Result<Option<Gram>> {
        let (sh, sw) = (length(h), length(wd));
        if sh.is_none() && sw.is_none() {
            return Ok(None);
        }
        let turn = |n: usize| {
            (0..n).flat_map(move |k| {
                let (s, c) = (-std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
                [c as f32, s as f32]
            })
        };
        let twiddles = self.weights(&turn(h).chain(turn(wd)).collect::<Vec<f32>>())?;
        let kinds = self.weights(&vec![0.0; 2 * planes])?;
        let (mut any, mut alike) = ([false; 3], Vec::new());
        let mut a = [Arg::P(w.ptr), Arg::P(kinds.ptr), u(h), u(wd), u(planes)];
        self.run("sv_gram_kind", (h * wd, planes), &mut a)?;
        if let Some(l) = &self.l {
            let differs = l.read::<f32>(kinds.ptr, 2 * planes)?;
            alike.extend(differs.chunks(2).map(|d| [d[0] == 0.0, d[1] == 0.0]));
            let kind = |a: &[bool; 2]| a.iter().position(|&a| a).unwrap_or(FULL);
            let own: Vec<usize> = alike.iter().map(kind).collect();
            own.iter().for_each(|&k| any[k] = true);
            l.upload(
                kinds.ptr,
                &own.iter().map(|&k| k as f32).collect::<Vec<_>>(),
            )?;
        }
        Ok(Some(Gram {
            h: sh,
            w: sw,
            twiddles,
            kinds,
            any,
            alike,
            turns: None,
        }))
    }

    /// Puts the phases `turns (sets, n)`, in the DFT's order along `w` or `h`, into the plan of `w`,
    /// and counts the planes it then does: `None` without kernels of that length, or if no
    /// device has read the planes yet.
    pub(super) fn turn(
        &self,
        w: &mut DevWeights,
        turns: &[C32],
        along_w: bool,
    ) -> Result<Option<usize>> {
        let Some(g) = w.gram.as_deref_mut() else {
            return Ok(None);
        };
        let (kind, own) = if along_w { (ROWS, g.w) } else { (COLS, g.h) };
        if own.is_none() {
            return Ok(None);
        }
        let flat: Vec<f32> = turns.iter().flat_map(|t| [t.re, t.im]).collect();
        g.turns = Some(self.weights(&flat)?);
        let Some(l) = &self.l else {
            return Ok(None);
        };
        let of = |a: &[bool; 2]| if a[kind] { kind as f32 } else { FULL as f32 };
        l.upload(g.kinds.ptr, &g.alike.iter().map(of).collect::<Vec<_>>())?;
        g.any = [ROWS, COLS, FULL].map(|k| k == kind);
        Ok(Some(g.alike.iter().filter(|a| a[kind]).count()))
    }

    /// Runs the fused kernels on the planes they are for, after `apart` on every plane when some
    /// plane is not: which way a plane goes, and so its bits, never depends on the others.
    pub(super) fn fused(
        &self,
        c: &Coils,
        maps: Option<&DevVector>,
        (w, l): (&DevWeights, Lead),
        x: &DevVector,
        (y, out): (&mut DevVector, &mut DevVector),
        apart: impl FnOnce(&mut DevVector, &mut DevVector) -> Result<()>,
    ) -> Result<()> {
        let (h, wd, hw) = (c.grid.h, c.grid.w, c.grid.plane());
        let plan = w
            .gram
            .as_deref()
            .filter(|g| c.sets <= SETS || g.turns.is_some());
        let own = |g: &Gram, k: usize| match k {
            ROWS => g.w.is_some(),
            COLS => g.h.is_some(),
            _ => g.w.is_some() && g.h.is_some(),
        };
        let all = |g: &Gram| (ROWS..=FULL).all(|k| !g.any[k] || own(g, k));
        // Measured, the cuFFT work area is needed for the calls that take that way.
        if self.l.is_none() || !plan.is_some_and(all) {
            apart(y, out)?;
        }
        let Some(g) = plan else {
            return Ok(());
        };
        same("weights", w.len, l.items * l.frames * hw)?;
        same("image", x.len, self.items * c.image())?;
        same("image", out.len, x.len)?;
        same("coil data", y.len, self.items * c.data())?;
        if let Some(m) = maps {
            same("coil maps", m.len, c.maps_len())?;
        }
        let ([si, sf], [wi, wf]) = (lead(c.maps), lead(l));
        let (y, out) = (Arg::P(y.ptr), Arg::P(out.ptr));
        // `ks` elements from one value of a line to the next, `ls` from a line to the next.
        let run = |name, (module, turn), [ks, ls]: [usize; 2], blocks, kind, to: &[Arg]| {
            let coils = if name == "sv_gram_in" || name == "sv_gram_mid" {
                c.coils
            } else {
                1
            };
            let planes = self.items * c.grid.frames * coils;
            let mut a = vec![
                Arg::P(maps.map_or(0, |m| m.ptr)),
                Arg::P(x.ptr),
                Arg::P(w.ptr),
                Arg::P(g.kinds.ptr),
                Arg::P(g.twiddles.ptr + 8 * turn as u64),
                Arg::L(hw as u64),
                u(ks),
                u(ls),
                u(c.coils),
                u(c.sets),
                u(c.grid.frames),
                si,
                sf,
                wi,
                wf,
                u(planes),
                u(kind),
            ];
            a.extend_from_slice(to);
            self.run_in(module, name, (blocks * BLOCK as usize, planes), &mut a)
        };
        let (line, to) = match &g.turns {
            Some(t) => ("sv_gram_turned", vec![Arg::P(t.ptr), out]),
            None => ("sv_gram_line", vec![out]),
        };
        // Each axis's module and where its twiddles start.
        let rows = g.w.map(|l| (l, (l.module, h)));
        let cols = g.h.map(|l| (l, (l.module, 0)));
        if let Some((_, m)) = rows.filter(|_| g.any[ROWS]) {
            run(line, m, [1, wd], h, ROWS, &to)?;
        }
        if let Some((_, m)) = cols.filter(|_| g.any[COLS]) {
            run(line, m, [wd, 1], wd, COLS, &to)?;
        }
        if let (Some((l, across)), Some((d, down)), true) = (rows, cols, g.any[FULL]) {
            run(
                "sv_gram_in",
                across,
                [1, wd],
                h.div_ceil(l.lines),
                FULL,
                &[y],
            )?;
            run(
                "sv_gram_mid",
                down,
                [wd, 1],
                wd.div_ceil(d.lines),
                FULL,
                &[y],
            )?;
            run("sv_gram_out", across, [1, wd], h, FULL, &[y, out])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_is_its_stages_and_every_stage_fits_a_block() {
        for l in &LENGTHS {
            let defined = |name: &str| -> usize {
                let at = l.module.source.split_once(name).unwrap().1.trim_start();
                at.split_once('u').unwrap().0.parse().unwrap()
            };
            assert_eq!((defined("GR_N"), defined("GR_LINES")), (l.n, l.lines));
            let (mut code, mut left) = (defined("GR_STAGES"), l.n);
            while code > 0 {
                let r = code & 31;
                assert!([2, 3, 4, 5, 6, 7, 8, 10, 16].contains(&r), "{}: {r}", l.n);
                assert!(l.n / r * l.lines <= BLOCK as usize, "{}: {r}", l.n);
                (code, left) = (code >> 5, left / r);
            }
            assert!(left == 1 && l.lines * l.n <= 2048, "{}", l.n);
        }
        assert!(length(320).is_some() && length(368).is_none());
    }
}
