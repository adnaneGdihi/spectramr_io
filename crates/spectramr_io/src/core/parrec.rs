//! Philips reconstructed images (`.par` + `.rec`) as a `Reader`: `[x, y, slice, volume]` in Fortran
//! order, first axis fastest, as the other volume readers return theirs.
//!
//! The `.rec` file is unsigned 8- or 16-bit little-endian pixels, one image after another; the
//! `index in REC file` of each `.par` row says which. A volume is the images that share echo,
//! dynamic, cardiac phase, image type, sequence, diffusion and label numbers, in the order the header
//! first names them; `attrs["volumes"]` lists what each is. Volumes that do not all hold every
//! slice once (an aborted scan) raise.
//! `scaling="dv"` returns `pixel * RS + RI` (the console's values), `"fp"` returns
//! `(pixel * RS + RI) / (RS * SS)`, comparable between images; RS, RI and SS are per image.
//! Images of different sizes are refused.

use super::dtype::DType;
use super::error::{Error, Result};
use super::geometry::{Frame, affine_attr};
use super::parrec_geometry;
use super::parrec_header::{Image, Par};
use super::plane_stack::{Planes, Values};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// Which of the header's two scalings applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    Displayed,
    FloatingPoint,
}

impl Scaling {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "dv" => Ok(Scaling::Displayed),
            "fp" => Ok(Scaling::FloatingPoint),
            _ => Err(Error::Value(format!(
                "scaling must be \"dv\" or \"fp\", got {s:?}"
            ))),
        }
    }

    fn of(self, i: &Image) -> (f64, f64) {
        let (rs, ri) = i.rescale;
        match self {
            Scaling::Displayed => (rs, ri),
            Scaling::FloatingPoint => (1.0 / i.scale_slope, ri / (rs * i.scale_slope)),
        }
    }
}

pub struct ParRec {
    rec: File,
    par: Par,
    dtype: DType,
    shape: [usize; 4],
    /// The `.par` row of image `slice + slices * volume`.
    rows: Vec<usize>,
    dims: Vec<Dim>,
    out: Vec<usize>,
    values: Values,
    scaling: Scaling,
}

fn uneven(why: &str) -> Error {
    Error::Value(format!(
        "the .par file does not list whole volumes: {why} (aborted scan or export?)"
    ))
}

/// `(slices, volumes, rows)`: the rows in `[slice, volume]` order, slice fastest.
fn volumes(images: &[Image]) -> Result<(usize, usize, Vec<usize>)> {
    let mut numbers: Vec<i64> = images.iter().map(|i| i.slice).collect();
    numbers.sort_unstable();
    numbers.dedup();
    let slices = numbers.len();
    if !images.len().is_multiple_of(slices) {
        return Err(uneven(&format!(
            "{} images of {slices} slices",
            images.len()
        )));
    }
    let count = images.len() / slices;
    let mut seen: HashMap<([i64; 8], i64), usize> = HashMap::new();
    let mut order: HashMap<([i64; 8], usize), usize> = HashMap::new();
    let mut rows = vec![usize::MAX; images.len()];
    for (r, i) in images.iter().enumerate() {
        // Version 4 has no gradient number, so equal keys repeat: the n-th repeat is a new volume.
        let n = seen.entry((i.volume_key(), i.slice)).or_insert(0);
        let next = order.len();
        let v = *order.entry((i.volume_key(), *n)).or_insert(next);
        *n += 1;
        let s = numbers.binary_search(&i.slice).unwrap_or(0);
        if v >= count {
            return Err(uneven(&format!("more than {count} volumes")));
        }
        rows[s + slices * v] = r;
    }
    if rows.contains(&usize::MAX) {
        return Err(uneven("a slice is missing"));
    }
    Ok((slices, count, rows))
}

impl ParRec {
    pub fn open_with(
        path: &Path,
        sel: &Selector,
        values: Values,
        scaling: Scaling,
        permit_truncated: bool,
    ) -> Result<Self> {
        let suffix = path.extension().map(|e| e.to_string_lossy().into_owned());
        let (par, rec) = match suffix.as_deref() {
            Some("PAR" | "REC") => ("PAR", "REC"),
            Some("par" | "rec") => ("par", "rec"),
            _ => {
                return Err(Error::Value(format!(
                    "{} is no .par or .rec file",
                    path.display()
                )));
            }
        };
        let par = Par::read(&path.with_extension(par))?;
        if !permit_truncated {
            par.check_whole()?;
        }
        let first = par.images[0].clone();
        let dtype = match first.bits {
            8 => DType::U8,
            16 => DType::U16,
            b => return Err(Error::Unsupported(format!("{b}-bit .rec pixels"))),
        };
        if let Some(i) = par
            .images
            .iter()
            .find(|i| (i.size, i.bits) != (first.size, first.bits))
        {
            return Err(Error::Unsupported(format!(
                "a .rec file with images of {:?} and {:?} pixels ({} and {} bits)",
                first.size, i.size, first.bits, i.bits
            )));
        }
        let n = par.images.len();
        let mut used = vec![false; n];
        for i in &par.images {
            let slot = usize::try_from(i.index).ok().and_then(|k| used.get_mut(k));
            match slot {
                Some(u) if !*u => *u = true,
                _ => {
                    return Err(Error::Value(format!(
                        "index in REC file {} is repeated or outside the {n} images listed",
                        i.index
                    )));
                }
            }
        }
        let axis = |v: i64| usize::try_from(v).ok().filter(|&v| v > 0);
        let (Some(x), Some(y)) = (axis(first.size[0]), axis(first.size[1])) else {
            return Err(Error::Value(format!(".rec image size {:?}", first.size)));
        };
        let rec = staged::open(&path.with_extension(rec))?;
        let len = rec.metadata()?.len();
        let need = [x, y, n]
            .iter()
            .try_fold(dtype.size() as u64, |p, &d| p.checked_mul(d as u64));
        if need != Some(len) {
            return Err(Error::Value(format!(
                "the .rec file has {len} bytes, but the .par file lists {n} images of {x} x {y} {}",
                dtype.name()
            )));
        }
        let (slices, count, rows) = volumes(&par.images)?;
        let shape = [x, y, slices, count];
        let dims = resolve(&sel.items, &shape)?;
        Ok(ParRec {
            out: out_shape(&dims),
            rec,
            par,
            dtype,
            shape,
            rows,
            dims,
            values,
            scaling,
        })
    }

    fn image(&self, slice: usize, volume: usize) -> &Image {
        &self.par.images[self.rows[slice + self.shape[2] * volume]]
    }

    /// `f` of the first slice of every volume.
    fn per_volume(&self, f: impl Fn(&Image) -> Attr) -> Attr {
        Attr::Tuple((0..self.shape[3]).map(|v| f(self.image(0, v))).collect())
    }
}

impl Reader for ParRec {
    const FORMAT: &'static str = "parrec";
    const OVERWRITES: bool = true;

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        Self::open_with(path, sel, Values::F64, Scaling::Displayed, false)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.values.dtype(self.dtype),
            shape: self.out.clone(),
            order: Order::F,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let [x, y, slices, volumes] = self.shape;
        let scale = |pick: fn((f64, f64)) -> f64| {
            let b = (0..volumes)
                .flat_map(|v| (0..slices).map(move |s| (s, v)))
                .flat_map(|(s, v)| pick(self.scaling.of(self.image(s, v))).to_ne_bytes())
                .collect();
            Attr::Array(DType::F64, vec![volumes, slices], b)
        };
        let geometry = parrec_geometry::volume(&self.par, [x, y, slices]);
        let text = |k: &str| self.par.general(k).map_or(Attr::None, Attr::from);
        let numbers = |k: &str| {
            self.par.numbers(k).map_or(Attr::None, |v| {
                Attr::Tuple(v.into_iter().map(Attr::Float).collect())
            })
        };
        let table = [
            ("contrast", self.per_volume(|i| Attr::Int(i.echo))),
            ("repetition", self.per_volume(|i| Attr::Int(i.dynamic))),
            ("phase", self.per_volume(|i| Attr::Int(i.phase))),
            ("image_type", self.per_volume(|i| Attr::Int(i.kind))),
            (
                "echo_time_ms",
                self.per_volume(|i| Attr::Float(i.echo_time)),
            ),
            ("b_value", self.per_volume(|i| Attr::Float(i.b_value))),
            (
                "gradient_ap_fh_rl",
                self.per_volume(|i| Attr::Tuple(i.gradient.map(Attr::Float).to_vec())),
            ),
            ("label", self.per_volume(|i| Attr::Int(i.label))),
        ];
        Ok(vec![
            ("source_format".into(), "parrec".into()),
            ("version".into(), self.par.version.as_str().into()),
            ("disk_dtype".into(), Attr::Dtype(self.dtype.name().into())),
            ("shape_on_disk".into(), shape_attr(&self.shape)),
            (
                "scaling_applied".into(),
                (self.values != Values::Stored).into(),
            ),
            ("scl_slopes".into(), scale(|s| s.0)),
            ("scl_inters".into(), scale(|s| s.1)),
            (
                "affine".into(),
                geometry.map_or(Attr::None, |g| affine_attr(&g.0)),
            ),
            ("frame".into(), Frame::Lps.name().into()),
            (
                "spacing".into(),
                geometry.map_or(Attr::None, |g| Attr::Tuple(g.1.map(Attr::Float).to_vec())),
            ),
            (
                "volumes".into(),
                Attr::Dict(table.map(|(k, v)| (k.to_string(), v)).to_vec()),
            ),
            ("protocol_name".into(), text("Protocol name")),
            ("patient_position".into(), text("Patient position")),
            ("scan_matrix".into(), numbers("Scan resolution")),
            ("fov_ap_fh_rl_mm".into(), numbers("FOV")),
            ("repetition_time_ms".into(), numbers("Repetition time")),
            ("flip_deg".into(), Attr::Float(self.image(0, 0).flip)),
            ("protocol_text".into(), self.par.text.as_str().into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let planes = Planes {
            file: &self.rec,
            dtype: self.dtype,
            big_endian: false,
            shape: &self.shape,
        };
        let bytes = (self.shape[0] * self.shape[1] * self.dtype.size()) as u64;
        let image = |p: usize| &self.par.images[self.rows[p]];
        planes.read(
            &self.dims,
            self.values,
            |p| image(p).index as u64 * bytes,
            |p| self.scaling.of(image(p)),
            out,
        )
    }
}
