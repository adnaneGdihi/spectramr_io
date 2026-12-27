//! Which line each missing line of a SMASH reconstruction is made from, and the pairs of lines its
//! harmonics are fitted on.

use super::raster::{Raster, lattice};
use super::stencil::{Plan, grouped, wrap};
use crate::core::error::{Error, Result};

/// How the harmonics' weights are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Calibration {
    Maps,
    /// One pair of lines per harmonic; the other lines off the lattice are not used.
    Auto,
    /// Every pair of sampled lines; all sampled lines are kept.
    VdAuto,
    Generalized,
}

impl Calibration {
    pub const NAMES: &'static [&'static str] = &["maps", "auto", "vd_auto", "generalized"];

    pub fn of(name: &str) -> Result<Self> {
        match name {
            "maps" => Ok(Self::Maps),
            "auto" => Ok(Self::Auto),
            "vd_auto" => Ok(Self::VdAuto),
            "generalized" => Ok(Self::Generalized),
            _ => Err(Error::Value(format!("smash: unknown calibration {name:?}"))),
        }
    }
}

/// The lines kept as measured, and `(harmonic, line)` of the others: the line `harmonic` lines
/// after its nearest kept one.
pub(super) struct Lines {
    pub kept: Vec<usize>,
    pub made: Vec<(isize, usize)>,
    /// Lines beyond the outermost kept ones that stay zero: they are further out than the widest
    /// gap between kept lines, or no pair of lines tells their harmonic.
    pub left: usize,
}

/// The nearest line of `kept` to `l`, the earlier of two.
fn nearest(kept: &[usize], l: usize) -> Option<usize> {
    kept.iter().copied().min_by_key(|k| (k.abs_diff(l), *k))
}

/// The lines `k` for which `k` and `k + m` are both sampled, `k` one of `from`.
fn pairs(on: &[bool], from: &[usize], m: isize) -> Vec<usize> {
    let set = |k: &usize| {
        let to = *k as isize + m;
        (0..on.len() as isize).contains(&to) && on[to as usize]
    };
    from.iter().copied().filter(set).collect()
}

impl Lines {
    pub fn of(r: &Raster, how: Calibration) -> Result<Self> {
        let on = r.frame(0);
        let sampled: Vec<usize> = (0..r.lines).filter(|&l| on[l]).collect();
        let kept: Vec<usize> = match how {
            Calibration::Auto => {
                let (step, first) = lattice(on, &r.band()).ok_or_else(|| {
                    Error::Value(
                        "smash: calibration=\"auto\" needs every R-th line and one run of lines \
                         about the centre; vd_auto takes any lines"
                            .into(),
                    )
                })?;
                (first..r.lines).step_by(step).filter(|&l| on[l]).collect()
            }
            _ => sampled,
        };
        let mut out = Lines {
            made: vec![],
            left: 0,
            kept,
        };
        let (Some(&first), Some(&last)) = (out.kept.first(), out.kept.last()) else {
            return Ok(out);
        };
        let gap = out.kept.windows(2).map(|v| v[1] - v[0]).max();
        let gap = gap.unwrap_or(1) as isize;
        for l in (0..r.lines).filter(|l| out.kept.binary_search(l).is_err()) {
            let Some(k) = nearest(&out.kept, l) else {
                continue;
            };
            let m = l as isize - k as isize;
            if m.abs() >= gap {
                out.left += 1;
                continue;
            }
            if how != Calibration::Maps && pairs(on, &out.kept, m).is_empty() {
                if (first..last).contains(&l) {
                    return Err(Error::Value(format!(
                        "smash: line {l} is {m} lines from the nearest sampled one, and no two \
                         sampled lines are {m} apart to fit that harmonic on; acquire more \
                         calibration lines or give maps"
                    )));
                }
                out.left += 1;
                continue;
            }
            out.made.push((m, l));
        }
        Ok(out)
    }

    /// The fits on pairs of lines: `coils` sources a harmonic behind the composite channel
    /// `coils`, one plan each because each has its own windows.
    pub fn fitted(&self, r: &Raster, coils: usize, how: Calibration) -> Vec<Plan> {
        let (on, hw) = (r.frame(0), (r.lines * r.along) as isize);
        let step = r.line_step as isize;
        let by = grouped((self.made.iter()).map(|(m, l)| (vec![(m + hw) as usize], *l)));
        by.into_iter()
            .map(|(m, lines)| {
                let m = m[0] as isize - hw;
                // From the point of the missing line: the coils m lines before, the composite here.
                let mut columns: Vec<u32> = (0..coils as isize)
                    .map(|c| wrap(c * hw - m * step))
                    .collect();
                columns.push(wrap(coils as isize * hw));
                let mut plan = Plan::new(columns, vec![0]);
                let mut from = pairs(on, &self.kept, m);
                if how == Calibration::Auto {
                    from.sort_by_key(|k| (k.abs_diff(r.lines / 2), *k));
                    from.truncate(1);
                }
                let place = |l: usize| (0..r.along).map(move |s| r.at(l, s));
                let at = |k: &usize| place((*k as isize + m) as usize).map(|p| p as u32);
                plan.origins = from.iter().flat_map(at).collect();
                plan.push(
                    0..coils,
                    [coils].into_iter(),
                    lines.into_iter().flat_map(place),
                );
                plan
            })
            .collect()
    }

    /// The fits on the maps, one plan over the [`taps`] of several masks: the kept lines are
    /// harmonic 0.
    pub fn mapped(&self, r: &Raster, coils: usize, taps: &[isize]) -> Plan {
        let (hw, n) = ((r.lines * r.along) as isize, coils + 1);
        let step = r.line_step as isize;
        let columns = (taps.iter())
            .flat_map(|t| (0..n as isize).map(move |c| wrap(c * hw + t * step)))
            .collect();
        let mut plan = Plan::new(columns, vec![0]);
        for (k, tap) in taps.iter().enumerate() {
            let made = (self.made.iter().filter(|v| v.0 == -tap)).map(|v| v.1);
            let kept = self.kept.iter().copied().filter(|_| *tap == 0);
            let own: Vec<usize> = kept.chain(made).collect();
            if own.is_empty() {
                continue;
            }
            let points = own
                .into_iter()
                .flat_map(|l| (0..r.along).map(move |s| r.at(l, s)));
            plan.push((0..coils).map(|c| k * n + c), [coils].into_iter(), points);
        }
        plan
    }
}

/// The lines, relative to the one made, that `all` read. The first is 0, the target; harmonic `m`
/// reads -`m`.
pub(super) fn taps<'a>(all: impl Iterator<Item = &'a Lines>) -> Vec<isize> {
    let mut out: Vec<isize> = all.flat_map(|l| l.made.iter().map(|v| -v.0)).collect();
    out.sort_unstable();
    out.dedup();
    out.insert(0, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(w: usize, on: impl Fn(usize) -> bool) -> Raster {
        let mask: Vec<f32> = (0..4 * w).map(|e| f32::from(u8::from(on(e % w)))).collect();
        Raster::new(&mask, (4, w)).unwrap()
    }

    #[test]
    fn lines_go_to_their_nearest_and_harmonics_keep_their_sign() {
        let r = columns(18, |l| l % 3 == 0 || (8..11).contains(&l));
        let vd = Lines::of(&r, Calibration::VdAuto).unwrap();
        assert!(vd.made.contains(&(1, 4)) && vd.made.contains(&(-1, 5)));
        assert!(!vd.made.iter().any(|v| (8..11).contains(&v.1)));
        let auto = Lines::of(&r, Calibration::Auto).unwrap();
        assert!(auto.made.contains(&(1, 10)) && auto.made.contains(&(-1, 8)));
        for plan in auto.fitted(&r, 2, Calibration::Auto) {
            assert_eq!(plan.origins.len(), 4, "one pair of lines of four samples");
        }
        // Beyond an unacquired border a line further out than the lattice's own gaps stays zero.
        let r = columns(24, |l| {
            (6..19).contains(&l) && (l % 3 == 0 || l == 10 || l == 11)
        });
        let vd = Lines::of(&r, Calibration::VdAuto).unwrap();
        assert_eq!((vd.left, vd.made.len()), (4 + 3, 2 + 2 + 6));
    }

    #[test]
    fn a_harmonic_without_a_pair_is_refused_by_its_distance() {
        let r = columns(18, |l| l % 3 == 0);
        let e = Lines::of(&r, Calibration::VdAuto).map(|_| ()).unwrap_err();
        assert!(e.to_string().contains("1 lines from the nearest"), "{e}");
        let maps = Lines::of(&r, Calibration::Maps).unwrap();
        let taps = taps([&maps].into_iter());
        assert_eq!(taps, [0, -2, -1, 1], "line 17 is two after line 15");
        let plan = maps.mapped(&r, 2, &taps);
        let mut all: Vec<u32> = plan.points.clone();
        all.sort_unstable();
        assert_eq!(all, (0..72).collect::<Vec<u32>>());
    }
}
