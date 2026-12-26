//! The volumes of a set of DICOM headers. Frames belong to one volume when they share the series,
//! the image size and sample type, the orientation, the image type and part (magnitude, phase,
//! real, imaginary) and every acquisition parameter (`dicom_acq.rs`): echo, inversion and
//! repetition time, flip angle, b-value and direction. Frames that agree in all of these and lie at
//! the same position are repeats: the k-th repeat at each position, in the order of temporal
//! position, acquisition number, instance number and frame, is time point k. Positions with
//! different numbers of repeats raise, since an incomplete time point cannot be told from a gap.
//! Names are in `dicom_names.rs`.

use super::dicom::{Error, Header, bad};
use super::dicom_geometry::{SAME_POS_MM, Slice, all_slices, dot, normal};
use super::dicom_names::name_all;
use std::collections::HashMap;

type Res<T> = Result<T, Error>;

/// One volume: its frames, and what its name is made from.
pub struct Group {
    pub name: String,
    pub slices: Vec<Slice>,
    /// Which of the distinct orientations it has.
    pub plane: usize,
    /// Its time point among `repeats` that agree in everything else, from 0.
    pub repeat: usize,
    pub repeats: usize,
}

/// Cosines closer than this are one orientation (`dicom_slices.rs` checks the same bound).
const SAME_COS: f64 = 1e-4;

/// The index of each slice's orientation among the distinct ones, in order of appearance.
fn orientations(slices: &[Slice]) -> Vec<usize> {
    let mut seen: Vec<Option<[f64; 6]>> = Vec::new();
    let same = |a: &Option<[f64; 6]>, b: &Option<[f64; 6]>| match (a, b) {
        (Some(a), Some(b)) => a.iter().zip(b).all(|(x, y)| (x - y).abs() <= SAME_COS),
        (a, b) => a.is_none() && b.is_none(),
    };
    let mut index = |s: &Slice| {
        // The newest first: frames of one orientation come together.
        let at = seen.iter().rposition(|o| same(o, &s.plane.iop));
        at.unwrap_or_else(|| {
            seen.push(s.plane.iop);
            seen.len() - 1
        })
    };
    slices.iter().map(&mut index).collect()
}

/// Everything two frames of one volume share, spelled exactly.
fn key(h: &Header, s: &Slice, plane: usize) -> String {
    let l = h.label(s.frame);
    format!(
        "{}|{}x{}|{:?}/{}|{:?}|{plane}|{}|{:?}|{:?}",
        h.series_uid,
        h.rows,
        h.cols,
        h.kind(),
        h.bits_stored,
        h.photometric,
        l.image_type,
        l.part,
        h.acq(s.frame)
    )
}

/// The k-th repeat at every position of `g`, for each k.
fn repeats(files: &[Header], mut g: Vec<Slice>) -> Res<Vec<Vec<Slice>>> {
    let (Some(iop), true) = (g[0].plane.iop, g.iter().all(|s| s.plane.ipp.is_some())) else {
        return Ok(vec![g]);
    };
    let n = normal(&iop)?;
    let proj = |s: &Slice| s.plane.ipp.map_or(0.0, |p| dot(&p, &n));
    let when = |s: &Slice| {
        let (h, l) = (&files[s.file], files[s.file].label(s.frame));
        (l.time, l.acquisition, h.instance, s.file, s.frame)
    };
    g.sort_by(|a, b| proj(a).total_cmp(&proj(b)));
    let mut stacks: Vec<Vec<Slice>> = Vec::new();
    for s in g {
        match stacks.last_mut() {
            Some(v) if (proj(&s) - proj(&v[0])).abs() < SAME_POS_MM => v.push(s),
            _ => stacks.push(vec![s]),
        }
    }
    let most = stacks.iter().map(Vec::len).max().unwrap_or(0);
    if let Some(v) = stacks.iter().find(|v| v.len() != most) {
        return bad(format!(
            "{} is one of {} images at its position where another position has {most}; a time \
             point of the folder is incomplete",
            files[v[0].file].path().display(),
            v.len()
        ));
    }
    for v in &mut stacks {
        v.sort_by_key(&when);
    }
    Ok((0..most)
        .map(|k| stacks.iter().map(|v| v[k]).collect())
        .collect())
}

/// The volumes of `files`, named, in the order of their series number and first instance.
pub fn split(files: &[Header]) -> Res<Vec<Group>> {
    let slices = all_slices(files);
    let planes = orientations(&slices);
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut sets: Vec<(usize, Vec<Slice>)> = Vec::new();
    for (s, plane) in slices.into_iter().zip(planes) {
        let at = *index
            .entry(key(&files[s.file], &s, plane))
            .or_insert(sets.len());
        if at == sets.len() {
            sets.push((plane, Vec::new()));
        }
        sets[at].1.push(s);
    }
    let mut groups = Vec::new();
    for (plane, set) in sets {
        let times = repeats(files, set)?;
        let repeats = times.len();
        groups.extend(times.into_iter().enumerate().map(|(repeat, slices)| Group {
            name: String::new(),
            slices,
            plane,
            repeat,
            repeats,
        }));
    }
    groups.sort_by_cached_key(|g| {
        let first = g.slices.iter().map(|s| (files[s.file].instance, s.frame));
        let h = &files[g.slices[0].file];
        (h.series_number, h.series_uid.clone(), first.min(), g.repeat)
    });
    name_all(files, &mut groups);
    Ok(groups)
}
