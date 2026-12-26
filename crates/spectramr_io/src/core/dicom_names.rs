//! Names of the volumes `dicom_split.rs` finds: the factors that differ, joined by `_`. A factor
//! that is the same in every volume of a series is left out, so a two-echo series gives `echo1`
//! and `echo2`, a diffusion series `b0_t1`, `b0_t2`, `b1000_dir1`, ..., and a time series `t001`.
//!
//! | part | factor | value |
//! |---|---|---|
//! | `s3` | series | SeriesNumber, or the order when it is missing or shared |
//! | `128x96` | image size | rows x columns |
//! | `plane2` | orientation | order of appearance |
//! | `echo2`, `ti1`, `tr1`, `fa15` | echo, inversion, repetition time; flip angle | rank of the value; the angle itself |
//! | `b1000`, `dir12` | diffusion | the b-value; order of appearance of the direction among those of that b-value |
//! | `phase` | part | magnitude, phase, real or imaginary |
//! | `type2` | image type | order among the image types of that part |
//! | `t004` | repeats | time point |
//!
//! Volumes that still share a name differ in something the table does not name (sample type, field
//! strength, ...) and get `_v1`, `_v2`.

use super::dicom::Header;
use super::dicom_acq::Acq;
use super::dicom_label::{Label, Part};
use super::dicom_split::Group;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// Distinct values in order of appearance: the 1-based order of each.
type Seen<K> = HashMap<K, usize>;

fn see<K: Hash + Eq>(seen: &mut Seen<K>, k: K) {
    let next = seen.len() + 1;
    seen.entry(k).or_insert(next);
}

/// The order of `k` where there is more than one value.
fn order<K: Hash + Eq>(seen: &Seen<K>, k: &K) -> Option<usize> {
    seen.get(k).copied().filter(|_| seen.len() > 1)
}

/// The first frame's header, parameters and labels stand for the volume: all its frames agree.
struct Of<'a>(&'a Header, &'a Group);

impl<'a> Of<'a> {
    fn acq(&self) -> &'a Acq {
        self.0.acq(self.1.slices[0].frame)
    }
    fn label(&self) -> &'a Label {
        self.0.label(self.1.slices[0].frame)
    }
    fn size(&self) -> (usize, usize) {
        (self.0.rows, self.0.cols)
    }
    fn b(&self) -> Option<u64> {
        self.acq().b_value.map(f64::to_bits)
    }
    fn direction(&self) -> Option<[u64; 3]> {
        self.acq().gradient.map(|g| g.map(f64::to_bits))
    }
}

type Get = fn(&Acq) -> Option<f64>;
/// Named by the rank of the value, and by the value itself.
const RANKED: [(&str, Get); 3] = [("echo", |a| a.te), ("ti", |a| a.ti), ("tr", |a| a.tr)];
const VALUED: [(&str, Get); 2] = [("fa", |a| a.flip), ("b", |a| a.b_value)];

/// What the volumes of one series differ in.
#[derive(Default)]
struct Factors<'a> {
    sizes: Seen<(usize, usize)>,
    planes: Seen<usize>,
    /// Sorted distinct values of each [`RANKED`] parameter.
    ranks: [Vec<f64>; 3],
    values: [Seen<Option<u64>>; 2],
    directions: HashMap<Option<u64>, Seen<[u64; 3]>>,
    parts: Seen<Option<Part>>,
    types: HashMap<Option<Part>, Seen<&'a str>>,
}

impl<'a> Factors<'a> {
    fn of(series: &[Of<'a>]) -> Self {
        let mut f = Factors::default();
        for g in series {
            let (a, l) = (g.acq(), g.label());
            see(&mut f.sizes, g.size());
            see(&mut f.planes, g.1.plane);
            for (v, (_, get)) in f.ranks.iter_mut().zip(RANKED) {
                v.extend(get(a));
            }
            for (v, (_, get)) in f.values.iter_mut().zip(VALUED) {
                see(v, get(a).map(f64::to_bits));
            }
            if let Some(d) = g.direction() {
                see(f.directions.entry(g.b()).or_default(), d);
            }
            see(&mut f.parts, l.part);
            see(f.types.entry(l.part).or_default(), l.image_type.as_str());
        }
        for v in &mut f.ranks {
            v.sort_by(f64::total_cmp);
            v.dedup();
        }
        f
    }

    /// The name parts that tell `me` from the other volumes of its series.
    fn parts(&self, me: &Of<'a>) -> Vec<String> {
        let (a, l) = (me.acq(), me.label());
        let mut out = Vec::new();
        if self.sizes.len() > 1 {
            out.push(format!("{}x{}", me.0.rows, me.0.cols));
        }
        if let Some(k) = order(&self.planes, &me.1.plane) {
            out.push(format!("plane{k}"));
        }
        for (v, (tag, get)) in self.ranks.iter().zip(RANKED) {
            if let Some(x) = get(a).filter(|_| v.len() > 1) {
                out.push(numbered(tag, v.partition_point(|y| *y < x) + 1, v.len()));
            }
        }
        for (v, (tag, get)) in self.values.iter().zip(VALUED) {
            if let Some(x) = get(a).filter(|_| v.len() > 1) {
                out.push(format!("{tag}{x}"));
            }
        }
        let dirs = self.directions.get(&me.b());
        if let Some(k) = me.direction().and_then(|d| order(dirs?, &d)) {
            out.push(format!("dir{k}"));
        }
        if let Some(p) = l.part.filter(|_| self.parts.len() > 1) {
            out.push(p.name().into());
        }
        let types = self.types.get(&l.part);
        if let Some(k) = types.and_then(|t| order(t, &l.image_type.as_str())) {
            out.push(format!("type{k}"));
        }
        if me.1.repeats > 1 {
            out.push(numbered("t", me.1.repeat + 1, me.1.repeats));
        }
        out
    }
}

fn numbered(tag: &str, k: usize, of: usize) -> String {
    let width = of.to_string().len();
    format!("{tag}{k:0width$}")
}

pub fn name_all(files: &[Header], groups: &mut [Group]) {
    let all: Vec<Of<'_>> = groups
        .iter()
        .map(|g| Of(&files[g.slices[0].file], g))
        .collect();
    // Groups are sorted by series, so each run of one UID is a series.
    let series: Vec<&[Of<'_>]> = all
        .chunk_by(|a, b| a.0.series_uid == b.0.series_uid)
        .collect();
    let numbers: Vec<Option<i64>> = series.iter().map(|s| s[0].0.series_number).collect();
    let distinct: HashSet<i64> = numbers.iter().flatten().copied().collect();
    let by_number = distinct.len() == series.len();
    let mut names = Vec::with_capacity(all.len());
    for (i, of) in series.iter().enumerate() {
        let shown = if by_number {
            numbers[i].unwrap_or(0)
        } else {
            i as i64 + 1
        };
        let factors = Factors::of(of);
        for me in *of {
            let mut p = factors.parts(me);
            if series.len() > 1 {
                p.insert(0, format!("s{shown}"));
            }
            names.push(if p.is_empty() {
                "volume".into()
            } else {
                p.join("_")
            });
        }
    }
    let mut seen: HashMap<String, (usize, usize)> = HashMap::new();
    for n in &names {
        seen.entry(n.clone()).or_default().0 += 1;
    }
    for (g, mut n) in groups.iter_mut().zip(names) {
        if let Some((count, used)) = seen.get_mut(&n)
            && *count > 1
        {
            *used += 1;
            n = format!("{n}_v{used}");
        }
        g.name = n;
    }
}
