//! Reading one named volume, or all of them, from a DICOM file or folder that holds several
//! (`dicom_split.rs`), and the record that describes each. Every volume goes through the one read
//! plan (`dicom_plan.rs`), so its slices, affine and rescale are those of a folder of its own.
//!
//! Directions: `b_vector` is the diffusion direction in the patient axes of the affine (LPS), as
//! DICOM stores it. `b_vector_image` is the same direction along the array's own axes, its cosines
//! with increasing (row, column, slice), in that order; it is a proper rotation or, for a
//! left-handed (row, column, slice) frame, a reflection of the first, and no FSL sign convention
//! is applied.

use super::dicom::{Error, Header, bad, pixel_samples, read_header, series_headers};
use super::dicom_geometry::{Slice, dot, normal, volume, xyz_affine};
use super::dicom_plan::{Float, Plan, no_ellipsis, not_bare, plan_files};
use super::dicom_series::any_headers;
use super::dicom_source::Source;
use super::dicom_split::{Group, split};
use super::geometry::Affine;
use super::reader::{Attr, Attrs, f64_array, shape_attr};
use super::select::{Ax, Selector};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Res<T> = Result<T, Error>;

fn tuple(v: [f64; 3]) -> Attr {
    Attr::Tuple(v.iter().map(|&x| x.into()).collect())
}

fn int(v: Option<i64>) -> Attr {
    v.map_or(Attr::None, Attr::Int)
}

/// The record of volume `g`: what `attrs["volume"]` holds and `list_dicom` adds to.
fn describe(files: &[Header], g: &Group) -> Attrs {
    let s = &g.slices[0];
    let h = &files[s.file];
    let (a, l) = (h.acq(s.frame), h.label(s.frame));
    let image = a.gradient.zip(s.plane.iop).and_then(|(d, iop)| {
        let n = normal(&iop).ok()?;
        Some([dot(&iop[3..], &d), dot(&iop[..3], &d), dot(&n, &d)])
    });
    let time = (g.repeats > 1).then_some(g.repeat as i64);
    vec![
        ("name".into(), g.name.as_str().into()),
        (
            "shape".into(),
            shape_attr(&[g.slices.len(), h.rows, h.cols]),
        ),
        ("series_number".into(), int(h.series_number)),
        ("series_description".into(), h.series_text.as_deref().into()),
        ("series_instance_uid".into(), h.series_uid.as_str().into()),
        ("image_type".into(), l.image_type.as_str().into()),
        ("part".into(), l.part.map(|p| p.name()).into()),
        ("echo_time".into(), a.te.into()),
        ("repetition_time".into(), a.tr.into()),
        ("inversion_time".into(), a.ti.into()),
        ("flip_angle".into(), a.flip.into()),
        ("b_value".into(), a.b_value.into()),
        ("b_vector".into(), a.gradient.map_or(Attr::None, tuple)),
        ("b_vector_image".into(), image.map_or(Attr::None, tuple)),
        ("time_index".into(), int(time)),
        ("acquisition_number".into(), int(l.acquisition)),
    ]
}

/// One volume: its own headers only, so that a series of many volumes is not copied per volume.
pub struct Volume {
    pub name: String,
    /// How many volumes its file or folder holds.
    pub held: usize,
    pub files: Arc<Vec<Header>>,
    slices: Vec<Slice>,
    record: Attrs,
}

impl Volume {
    fn of(files: &[Header], g: &Group, held: usize) -> Self {
        let mut used: Vec<usize> = g.slices.iter().map(|s| s.file).collect();
        used.sort_unstable();
        used.dedup();
        let place = |s: &Slice| Slice {
            file: used.partition_point(|&f| f < s.file),
            ..*s
        };
        Volume {
            name: g.name.clone(),
            held,
            slices: g.slices.iter().map(place).collect(),
            files: Arc::new(used.iter().map(|&f| files[f].clone()).collect()),
            record: describe(files, g),
        }
    }

    pub fn n_slices(&self) -> usize {
        self.slices.len()
    }

    /// The RAS affine of its (x, y, z) array; none when its slices have no place or no uniform one.
    fn place(&self) -> Option<Affine> {
        let v = volume(&self.files, Some(self.slices.clone()), true).ok()?;
        v.affine.map(|a| xyz_affine(&a))
    }

    /// The record, `affine` and `acquisition`, and the file of the first slice (none of a buffer).
    fn listing(mut self) -> (Attrs, Option<PathBuf>) {
        let affine = self
            .place()
            .map_or(Attr::None, |a| f64_array(&[4, 4], a.into_iter().flatten()));
        let s = &self.slices[0];
        let h = &self.files[s.file];
        self.record.push(("affine".into(), affine));
        self.record
            .push(("acquisition".into(), Attr::Dict(h.acq(s.frame).writable())));
        let file = match &h.src {
            Source::Path(p) => Some(p.clone()),
            Source::Bytes(_) => None,
        };
        (self.record, file)
    }

    /// MagneticFieldStrength of its first slice, in tesla.
    pub fn field_strength(&self) -> Option<f64> {
        let s = self.slices.first()?;
        self.files[s.file].acq(s.frame).b0
    }

    /// Its read plan, always over (slice, row, column).
    pub fn plan(
        &self,
        label: &Path,
        index: &[Ax],
        float: Option<Float>,
        rescale: bool,
    ) -> Res<Plan> {
        let mut p = plan_files(
            self.files.clone(),
            Some(self.slices.clone()),
            label,
            true,
            index,
            float,
            rescale,
        )?;
        p.volume = self.record.clone();
        Ok(p)
    }
}

fn headers(src: &Source) -> Res<(Arc<Vec<Header>>, Vec<Group>)> {
    let files = match src.series_dir() {
        Some(dir) => series_headers(dir)?,
        None => Arc::new(vec![read_header(src, false)?]),
    };
    let groups = split(&files)?;
    Ok((files, groups))
}

/// The record and one file of every volume of a file or folder, in the order of series and
/// instance. A volume whose slices form no stack is listed without an affine.
pub fn list(src: &Source) -> Res<Vec<(Attrs, Option<PathBuf>)>> {
    let (files, groups) = headers(src)?;
    let of = |g| Volume::of(&files, g, groups.len()).listing();
    Ok(groups.iter().map(of).collect())
}

/// `volumes` in a message: at most a dozen names.
fn names(groups: &[Group]) -> String {
    let shown: Vec<&str> = groups.iter().take(12).map(|g| g.name.as_str()).collect();
    let more = groups.len() - shown.len();
    let tail = if more > 0 {
        format!(", and {more} more")
    } else {
        String::new()
    };
    format!("{}{tail}", shown.join(", "))
}

/// `e`, the refusal of `files` as one volume, with the volumes they hold when they hold several.
pub fn listed(e: Error, files: &[Header]) -> Error {
    let Error::Value(m) = e else { return e };
    match split(files) {
        Ok(g) if g.len() > 1 => Error::Value(format!(
            "{m}. It holds {} volumes: {}; choose one with volume=, or see list_dicom",
            g.len(),
            names(&g)
        )),
        _ => Error::Value(m),
    }
}

fn named<'a>(src: &Source, groups: &'a [Group], name: &str) -> Res<&'a Group> {
    groups.iter().find(|g| g.name == name).ok_or_else(|| {
        Error::Key(format!(
            "{} has no volume {name:?}; it holds {}",
            src.label().display(),
            names(groups)
        ))
    })
}

/// The volume of `src` called `name`, or its only one; several and no name raise with the names.
pub fn one(src: &Source, name: Option<&str>) -> Res<Volume> {
    let (files, groups) = headers(src)?;
    let g = match (name, &groups[..]) {
        (Some(n), _) => named(src, &groups, n)?,
        (None, [g]) => g,
        _ => {
            return bad(format!(
                "{} holds {} volumes and the record names none: {}",
                src.label().display(),
                groups.len(),
                names(&groups)
            ));
        }
    };
    Ok(Volume::of(&files, g, groups.len()))
}

/// Every volume of the folder `dir`; none when it holds no DICOM file.
pub fn all(dir: &Path) -> Res<Vec<Volume>> {
    let files = any_headers(dir)?;
    let groups = split(&files)?;
    let of = |g| Volume::of(&files, g, groups.len());
    Ok(groups.iter().map(of).collect())
}

/// The read plans of the volumes called `wanted`, in that order; `None` is all of them.
pub fn open(
    src: &Source,
    wanted: Option<&[String]>,
    sel: &Selector,
    float: Option<Float>,
    rescale: bool,
) -> Res<Vec<(String, Plan)>> {
    not_bare(sel)?;
    let index = &sel.items;
    no_ellipsis(index)?;
    let (files, groups) = headers(src)?;
    let picked: Vec<&Group> = match wanted {
        Some(w) => w
            .iter()
            .map(|n| named(src, &groups, n))
            .collect::<Res<_>>()?,
        None => groups.iter().collect(),
    };
    let plan = |g: &Group| {
        let p = Volume::of(&files, g, groups.len()).plan(src.label(), index, float, rescale)?;
        Ok((g.name.clone(), p))
    };
    let mut plans = picked.into_iter().map(plan).collect::<Res<Vec<_>>>()?;
    if let [h] = &files[..]
        && h.pixel_at.is_none()
        && plans.len() > 1
    {
        let samples = Arc::new(pixel_samples(h)?);
        plans
            .iter_mut()
            .for_each(|(_, p)| p.samples = Some(samples.clone()));
    }
    Ok(plans)
}

#[cfg(test)]
#[path = "dicom_split_tests.rs"]
mod tests;
