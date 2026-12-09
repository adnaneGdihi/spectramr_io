//! `Image`: one `(C, X, Y, Z)` array with its affine, kind, domain and metadata, after
//! `data/volumes/image.py::Image`.
//!
//! Constructor rules kept from the owner: the array is 4-D; uint16 is widened to int32 (torch has
//! no usable uint16); a missing affine is the identity. bool arrives as uint8 (the binding views
//! numpy bool as its bytes, which the owner's `.to(torch.uint8)` also produces). `Kind::Scalar`
//! is the owner's `ScalarImage` (type `intensity`), `Kind::Label` its `LabelMap`. The domain tag
//! is new: k-space must be complex (`types.py::as_kspace` raises otherwise).
//! Lazy loading from a path is not here: a reader decodes into the array (`core/`).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::array::Array;
use super::geometry::{self, IDENTITY};
use super::subject::Meta;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `intensity`: a `ScalarImage`.
    Scalar,
    /// `label`: a `LabelMap`.
    Label,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Image,
    KSpace,
}

#[derive(Clone, Debug)]
pub struct Image<'a> {
    data: Array<'a>,
    affine: Affine,
    pub kind: Kind,
    pub domain: Domain,
    /// Per-image keys beside the protected ones, in insertion order.
    pub meta: Vec<(String, Meta)>,
}

impl<'a> Image<'a> {
    pub fn new(
        data: Array<'a>,
        affine: Option<Affine>,
        kind: Kind,
        domain: Domain,
    ) -> Result<Self> {
        check_ndim(data.ndim())?;
        if domain == Domain::KSpace && !data.dtype().is_complex() {
            return Err(Error::Value(format!(
                "expected a complex tensor, got {}",
                data.dtype().name()
            )));
        }
        let affine = affine.unwrap_or(IDENTITY);
        let data = if stored_dtype(data.dtype()) == data.dtype() {
            data
        } else {
            widen_u16(&data)?
        };
        Ok(Image {
            data,
            affine,
            kind,
            domain,
            meta: Vec::new(),
        })
    }

    pub fn data(&self) -> &Array<'a> {
        &self.data
    }

    /// Replace the array (a stage's output); the 4-D rule and the uint16 widening apply again.
    pub fn set_data(&mut self, data: Array<'a>) -> Result<()> {
        let fresh = Image::new(data, Some(self.affine), self.kind, self.domain)?;
        self.data = fresh.data;
        Ok(())
    }

    /// Replace the array with a stage's output, kept in its own dtype (no widening): the plane's
    /// operations return what they computed, as the binding's tensors do.
    pub fn replace_data(&mut self, data: Array<'a>) -> Result<()> {
        check_ndim(data.ndim())?;
        self.data = data;
        Ok(())
    }

    /// The array, leaving an empty one of its dtype for a stage that replaces it next, so an
    /// owned array is moved, not copied.
    pub fn take_data(&mut self) -> Result<Array<'a>> {
        let empty = Array::zeros_of(self.data.dtype(), &[0, 0, 0, 0])?;
        Ok(std::mem::replace(&mut self.data, empty))
    }

    /// An image over `data` as held (the binding lifts a tensor of any dtype without widening).
    pub fn held(data: Array<'a>, affine: Affine, kind: Kind, domain: Domain) -> Result<Self> {
        check_ndim(data.ndim())?;
        Ok(Image {
            data,
            affine,
            kind,
            domain,
            meta: Vec::new(),
        })
    }

    pub fn into_data(self) -> Array<'a> {
        self.data
    }

    pub fn affine(&self) -> &Affine {
        &self.affine
    }

    pub fn set_affine(&mut self, a: Affine) {
        self.affine = a;
    }

    /// `(C, X, Y, Z)`.
    pub fn shape(&self) -> [usize; 4] {
        let s = self.data.shape();
        [s[0], s[1], s[2], s[3]]
    }

    pub fn spatial_shape(&self) -> [usize; 3] {
        let s = self.shape();
        [s[1], s[2], s[3]]
    }

    pub fn num_channels(&self) -> usize {
        self.shape()[0]
    }

    pub fn is_2d(&self) -> bool {
        self.shape()[3] == 1
    }

    pub fn spacing(&self) -> [f64; 3] {
        geometry::spacing(&self.affine)
    }

    pub fn origin(&self) -> [f64; 3] {
        geometry::origin(&self.affine)
    }

    pub fn orientation(&self) -> Result<[Option<char>; 3]> {
        geometry::orientation(&self.affine)
    }

    pub fn itemsize(&self) -> usize {
        self.data.itemsize()
    }

    /// Bytes of the data (the owner's float `memory`).
    pub fn memory(&self) -> usize {
        self.data.nbytes()
    }
}

/// An image holds `(C, X, Y, Z)` data.
pub fn check_ndim(ndim: usize) -> Result<()> {
    if ndim != 4 {
        return Err(Error::Value(format!(
            "Input tensor must be 4D, but it is {ndim}D"
        )));
    }
    Ok(())
}

/// The dtype an image stores for data of `d`: uint16 widens to int32 (torch has no usable
/// uint16) and bool is held as its uint8 bytes; the rest are kept.
pub fn stored_dtype(d: DType) -> DType {
    match d {
        DType::U16 => DType::I32,
        DType::Bool => DType::U8,
        d => d,
    }
}

fn widen_u16(a: &Array<'_>) -> Result<Array<'static>> {
    let v: Vec<i32> = a.view::<u16>()?.iter().map(|&x| i32::from(x)).collect();
    Array::owned(a.shape(), v)
}
