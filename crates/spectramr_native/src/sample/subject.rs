//! `Subject`: an insertion-ordered map of name -> `Image` or metadata value, with the history of
//! applied stages, after `data/volumes/subject.py::Subject`.
//!
//! Kept from the owner: a subject without an image is refused (TypeError); inserting an existing
//! name replaces the value in place (dict semantics, position kept); `shape`, `spatial_shape` and
//! `spacing` first check every image agrees (`np.allclose`, rtol = atol = 1e-6) and raise naming
//! the attribute; `orientation` must be equal; `images(true)` returns intensity images only.
//! The history is `(stage name, parameters)` per applied stage; the owner rebuilds transform
//! objects from it, which is the transform registry's job, not this container's. A tensor that is
//! not an image (a coil mask, a covariance, a stamp) is an `Entry::Array`; `bool` marks a bool
//! tensor held as its bytes. A stage that mirrors entries into attributes, as the owner's
//! `update_attributes`, asks for it with `request_sync`.

use super::super::core::error::{Error, Result};
use super::array::Array;
use super::image::{Image, Kind};
use super::pyrepr;

/// A metadata value: the types a `Subject` carries besides images.
#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    List(Vec<Meta>),
    /// The values below are what a history record needs to rebuild a transform's arguments.
    None,
    Tuple(Vec<Meta>),
    Map(Vec<(String, Meta)>),
    /// A float64 (or, `f32`, float32) numpy array; float32 values are held exactly.
    Floats {
        shape: Vec<usize>,
        values: Vec<f64>,
        f32: bool,
    },
}

#[derive(Clone, Debug)]
pub enum Entry<'a> {
    Image(Image<'a>),
    Meta(Meta),
    Array { data: Array<'a>, bool: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub name: String,
    pub params: Vec<(String, Meta)>,
}

#[derive(Clone, Debug)]
pub struct Subject<'a> {
    entries: Vec<(String, Entry<'a>)>,
    history: Vec<Stage>,
    sync: bool,
}

/// `np.allclose(value, first, rtol, atol)` over equal-length vectors (b is the reference).
pub fn allclose(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&x, &y)| (x - y).abs() <= atol + rtol * y.abs())
}

impl<'a> Subject<'a> {
    pub fn new(entries: Vec<(String, Entry<'a>)>) -> Result<Self> {
        let mut s = Subject {
            entries: Vec::new(),
            history: Vec::new(),
            sync: false,
        };
        for (k, v) in entries {
            s.insert(k, v);
        }
        if s.images(false).is_empty() {
            return Err(Error::Type(
                "A subject without images cannot be created".into(),
            ));
        }
        Ok(s)
    }

    /// The entries of a plain-dict item (`flow_sample.py`'s `FlowSample`), which holds no image:
    /// no subject transform reads it, so the image requirement of [`Subject::new`] does not apply.
    pub fn fields(entries: Vec<(String, Entry<'a>)>) -> Self {
        Subject {
            entries,
            history: Vec::new(),
            sync: false,
        }
    }

    /// Insert or replace (position kept on replace).
    pub fn insert(&mut self, name: String, value: Entry<'a>) {
        match self.entries.iter_mut().find(|(k, _)| *k == name) {
            Some(slot) => slot.1 = value,
            None => self.entries.push((name, value)),
        }
    }

    /// Replace `name` and move it last (`remove_image` then `add_image`).
    pub fn reinsert(&mut self, name: &str, value: Entry<'a>) {
        self.entries.retain(|(k, _)| k != name);
        self.entries.push((name.to_owned(), value));
    }

    pub fn get(&self, name: &str) -> Option<&Entry<'a>> {
        self.entries.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    pub fn image(&self, name: &str) -> Result<&Image<'a>> {
        match self.get(name) {
            Some(Entry::Image(i)) => Ok(i),
            Some(_) => Err(Error::Key(format!("{name:?} is not an image"))),
            None => Err(Error::Key(name.to_owned())),
        }
    }

    pub fn image_mut(&mut self, name: &str) -> Result<&mut Image<'a>> {
        match self.entries.iter_mut().find(|(k, _)| k == name) {
            Some((_, Entry::Image(i))) => Ok(i),
            Some(_) => Err(Error::Key(format!("{name:?} is not an image"))),
            None => Err(Error::Key(name.to_owned())),
        }
    }

    /// Removing the last image is refused: the subject would be invalid.
    pub fn remove(&mut self, name: &str) -> Result<Entry<'a>> {
        let pos = self
            .entries
            .iter()
            .position(|(k, _)| k == name)
            .ok_or_else(|| Error::Key(name.to_owned()))?;
        let is_last_image =
            matches!(self.entries[pos].1, Entry::Image(_)) && self.images(false).len() == 1;
        if is_last_image {
            return Err(Error::Value(format!(
                "{name:?} is the subject's only image"
            )));
        }
        Ok(self.entries.remove(pos).1)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    /// The keys as Python's `sorted(subject.keys())` orders them (code point order).
    pub fn sorted_keys(&self) -> Vec<&str> {
        let mut k: Vec<&str> = self.keys().collect();
        k.sort_unstable();
        k
    }

    /// `(name, image)` in insertion order; `intensity_only` keeps `Kind::Scalar`.
    pub fn images(&self, intensity_only: bool) -> Vec<(&str, &Image<'a>)> {
        self.entries
            .iter()
            .filter_map(|(k, v)| match v {
                Entry::Image(i) if !intensity_only || i.kind == Kind::Scalar => {
                    Some((k.as_str(), i))
                }
                _ => None,
            })
            .collect()
    }

    /// The metadata entries in insertion order.
    pub fn metadata(&self) -> Vec<(&str, &Meta)> {
        self.entries
            .iter()
            .filter_map(|(k, v)| match v {
                Entry::Meta(m) => Some((k.as_str(), m)),
                _ => None,
            })
            .collect()
    }

    /// The tensor entry `name` and whether it is a bool tensor; None when absent or not a tensor.
    pub fn array(&self, name: &str) -> Option<(&Array<'a>, bool)> {
        match self.get(name) {
            Some(Entry::Array { data, bool }) => Some((data, *bool)),
            _ => None,
        }
    }

    /// Insert (or replace) the tensor entry `name`.
    pub fn insert_array(&mut self, name: &str, data: Array<'a>, bool: bool) {
        self.insert(name.to_owned(), Entry::Array { data, bool });
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Mirror the entries into the subject's attributes at hand-back (`update_attributes`).
    pub fn request_sync(&mut self) {
        self.sync = true;
    }

    pub fn wants_sync(&self) -> bool {
        self.sync
    }

    fn first(&self) -> &Image<'a> {
        // `new` guarantees an image and `remove` keeps one.
        self.images(false)[0].1
    }

    /// The owner's `check_consistent_attribute` and its message (shape and spacing tuples
    /// print as Python does; an affine prints as its 16 numbers).
    fn consistent(&self, attr: &str, f: impl Fn(&Image<'a>) -> Vec<f64>) -> Result<()> {
        let imgs = self.images(false);
        let (n0, first) = (imgs[0].0, f(imgs[0].1));
        let ints = attr != "spacing" && attr != "affine";
        for (name, img) in &imgs[1..] {
            let v = f(img);
            if !allclose(&v, &first, 1e-6, 1e-6) {
                let shown = pyrepr::pair_dict(
                    n0,
                    &pyrepr::tuple(&first, ints),
                    name,
                    &pyrepr::tuple(&v, ints),
                );
                return Err(Error::Runtime(format!(
                    "More than one value for \"{attr}\" found:\n{shown}"
                )));
            }
        }
        Ok(())
    }

    pub fn shape(&self) -> Result<[usize; 4]> {
        self.consistent("shape", |i| i.shape().iter().map(|&d| d as f64).collect())?;
        Ok(self.first().shape())
    }

    pub fn spatial_shape(&self) -> Result<[usize; 3]> {
        self.consistent("spatial_shape", |i| {
            i.spatial_shape().iter().map(|&d| d as f64).collect()
        })?;
        Ok(self.first().spatial_shape())
    }

    pub fn spacing(&self) -> Result<[f64; 3]> {
        self.consistent("spacing", |i| i.spacing().to_vec())?;
        Ok(self.first().spacing())
    }

    pub fn check_consistent_affine(&self) -> Result<()> {
        self.consistent("affine", |i| i.affine().iter().flatten().copied().collect())
    }

    pub fn orientation(&self) -> Result<[Option<char>; 3]> {
        let first = self.first().orientation()?;
        for (name, img) in self.images(false) {
            if img.orientation()? != first {
                return Err(Error::Runtime(format!(
                    "More than one value for \"orientation\" found ({name})"
                )));
            }
        }
        Ok(first)
    }

    pub fn is_2d(&self) -> bool {
        self.images(false).iter().all(|(_, i)| i.is_2d())
    }

    pub fn add_stage(&mut self, name: &str, params: Vec<(String, Meta)>) {
        self.history.push(Stage {
            name: name.to_owned(),
            params,
        });
    }

    pub fn history(&self) -> &[Stage] {
        &self.history
    }

    /// The entries and the history, by value (the binding moves stage outputs out).
    pub fn into_parts(self) -> (Vec<(String, Entry<'a>)>, Vec<Stage>) {
        (self.entries, self.history)
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }
}
