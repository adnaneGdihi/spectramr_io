//! The geometry the `ismrmrd` source hands its adjoint head with each item, read off the file's
//! XML header (`core::ismrmrd_matrix`):
//!
//! - the image size [`SIZE_KEY`] `[H, W]`: `im_size` as given, `reconspace` (the first encoding's
//!   reconSpace matrix), or, absent, the encodedSpace matrix (the owner's fallback);
//! - the coordinate axes [`AXES_KEY`] `[c0, c1, s0, s1]`: the trajectory columns holding kx and ky
//!   (`k_columns`: 0 and 1, or the `X` and `Y` columns of a field-camera basis) and the scale of
//!   each: `trajectory_scale` as one number for both, or `reconspace`, `FOV / N` per axis in metres,
//!   which maps a trajectory stored in rad/m onto radians per voxel.
//!
//! Under `trajectory_scale: reconspace` the image must be the reconSpace matrix, since the scale
//! fixes the voxel; any other size is refused by name. A header declaring a `kBasisType` stores k
//! in rad/m, so a numeric scale on it is refused by name at index build (the vf_35 arms' `2*pi`);
//! out-of-range coordinates stay the NUFFT plan's refusal.

use super::super::core::error::{Error, Result};
use super::super::core::ismrmrd_matrix::{first_encoded_matrix, first_recon_space, k_columns};
use super::super::core::reader::{Attr, Attrs};
use super::super::sample::Meta;
use super::options::Options;

/// The metadata key the source hands the head its image size under.
pub const SIZE_KEY: &str = "ismrmrd_im_size";
/// The metadata key the source hands the head its coordinate columns and scales under.
pub const AXES_KEY: &str = "ismrmrd_k_axes";
/// The option value that reads a size or scale off the header's reconSpace.
pub const RECONSPACE: &str = "reconspace";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    Encoded,
    Fixed(i64, i64),
    Recon,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    Factor(f64),
    Recon,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub size: Size,
    pub scale: Scale,
}

/// The header text of `path`'s read record; none reads as empty, a non-text header is refused.
pub fn xml_of<'a>(attrs: &'a Attrs, path: &str) -> Result<&'a str> {
    match attrs.iter().find(|(n, _)| n == "xml").map(|(_, v)| v) {
        Some(Attr::Str(x)) => Ok(x.as_str()),
        None | Some(Attr::None) => Ok(""),
        Some(_) => Err(Error::Value(format!(
            "ISMRMRD xml header of {path} is not text"
        ))),
    }
}

/// The first encoding's encodedSpace `[x, y]`, the owner's text when there is none.
pub fn encoded_size(xml: &str) -> Result<(i64, i64)> {
    match first_encoded_matrix(xml)? {
        Some([x, y, _]) if x > 0 && y > 0 => Ok((x, y)),
        _ => Err(Error::Value(
            "ismrmrd_kspace: no im_size set and the XML header carries no encodedSpace \
             matrixSize — declare data.ismrmrd.im_size=[H, W]."
                .into(),
        )),
    }
}

impl Geometry {
    /// `im_size` (when given) and `trajectory_scale`; an unknown value raises.
    pub fn parse(o: &Options<'_>) -> Result<Self> {
        let size = if !o.given("im_size") {
            Size::Encoded
        } else if matches!(o.raw("im_size")?, Meta::Str(s) if s == RECONSPACE) {
            Size::Recon
        } else {
            let got = match o.ints("im_size") {
                Ok(v) => match v.as_slice() {
                    &[h, w] if h > 0 && w > 0 => return Self::with(o, Size::Fixed(h, w)),
                    _ => format!("{v:?}"),
                },
                Err(_) => format!("{:?}", o.raw("im_size")?),
            };
            return Err(Error::Value(format!(
                "ismrmrd.im_size must be [H, W] (two ints) or null; both positive, or \
                 {RECONSPACE:?}, got {got}."
            )));
        };
        Self::with(o, size)
    }

    fn with(o: &Options<'_>, size: Size) -> Result<Self> {
        let scale = match o.raw("trajectory_scale")? {
            Meta::Str(s) if s == RECONSPACE => Scale::Recon,
            Meta::Float(x) if x.is_finite() => Scale::Factor(*x),
            v => {
                return Err(Error::Value(format!(
                    "ismrmrd.trajectory_scale must be a finite float or {RECONSPACE:?}, got {v:?}."
                )));
            }
        };
        Ok(Geometry { size, scale })
    }

    /// At index build: a numeric scale on a header declaring a `kBasisType` (k in rad/m), refused
    /// by name. A Cartesian file (`td` 0) is left to the read's own refusal.
    pub fn refuse_factor_on_basis(&self, xml: &str, td: usize, path: &str) -> Result<()> {
        let Scale::Factor(f) = self.scale else {
            return Ok(());
        };
        if td == 0
            || !k_columns(xml, td)
                .map_err(|e| Error::Value(format!("{path}: {e}")))?
                .1
        {
            return Ok(());
        }
        Err(Error::Value(format!(
            "ismrmrd: {path} declares a kBasisType, so its k is in rad/m, and trajectory_scale \
             {f} does not convert it to radians per voxel: declare trajectory_scale \
             {RECONSPACE:?} and im_size {RECONSPACE:?}"
        )))
    }

    /// The `[H, W]` and `[c0, c1, s0, s1]` metadata of a file with header `xml` and `td`
    /// trajectory dimensions.
    pub fn resolve(&self, xml: &str, td: usize, path: &str) -> Result<(Meta, Meta)> {
        let recon = || {
            first_recon_space(xml)?.ok_or_else(|| {
                Error::Value(format!(
                    "ismrmrd: {path} declares no reconSpace matrixSize and fieldOfView_mm, which \
                     {RECONSPACE:?} reads"
                ))
            })
        };
        let (h, w) = match self.size {
            Size::Fixed(h, w) => (h, w),
            Size::Encoded => encoded_size(xml)?,
            Size::Recon => recon()?.matrix,
        };
        let ([c0, c1], _) = k_columns(xml, td).map_err(|e| Error::Value(format!("{path}: {e}")))?;
        let [s0, s1] = match self.scale {
            Scale::Factor(f) => [f, f],
            Scale::Recon => {
                let r = recon()?;
                if r.matrix != (h, w) {
                    return Err(Error::Value(format!(
                        "ismrmrd: trajectory_scale {RECONSPACE:?} fixes the voxel of {path}'s \
                         reconSpace matrix {:?}, but the image size is {:?}: declare im_size \
                         {RECONSPACE:?}",
                        r.matrix,
                        (h, w)
                    )));
                }
                r.spacing_m()
            }
        };
        let int = |c: usize| Meta::Int(c as i64);
        Ok((
            Meta::List(vec![Meta::Int(h), Meta::Int(w)]),
            Meta::List(vec![int(c0), int(c1), Meta::Float(s0), Meta::Float(s1)]),
        ))
    }
}
