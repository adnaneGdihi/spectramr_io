//! `CentredFit`: one array field fitted to a target shape along every axis, zeros where padded, the
//! odd voxel AFTER the kept window on crop and pad (`kernels::math::pad::centred_fit_map`; not
//! `CropOrPad`'s placement, which puts it before). The head of `fmri_volume`, the owner's
//! `_center_fit`.
//!
//! `shape` is in the source's axis order and `order` names, per served axis, the source axis it
//! is: the fit is per axis, so fitting the served array to the permuted shape is the fit before the
//! permutation, byte for byte. No `shape` leaves the field as it is. Equivalence: bitwise (a byte
//! gather). Peak memory: the field and its fitted copy.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::pad::centred_fit_map;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::{Entry, Subject};
use super::crop_pad::gathered;
use super::{Stage, StageCtx, StageSpec};

pub struct CentredFit {
    pub(crate) key: String,
    /// The target shape in served axis order, or None for no fit.
    pub(crate) shape: Option<Vec<usize>>,
}

impl StageSpec for CentredFit {
    const SPEC: Spec = Spec {
        name: "CentredFit",
        options: &[
            Opt::required("key", Ty::Text),
            Opt::required("order", Ty::Ints),
            Opt::optional("shape", Ty::Ints),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let order = a.ints("order")?;
        let n = order.len();
        let mut seen = vec![false; n];
        for &o in &order {
            match usize::try_from(o).ok().filter(|&i| i < n && !seen[i]) {
                Some(i) => seen[i] = true,
                None => return Err(a.wrong_value("order")),
            }
        }
        let shape = match a.optional("shape")? {
            None => None,
            Some(_) => {
                let s = a.ints("shape")?;
                if s.len() != n || s.iter().any(|&d| d < 0) {
                    return Err(Refusal::owner(
                        Class::Value,
                        format!("CentredFit shape must be {n} sizes >= 0, got {s:?}"),
                    ));
                }
                Some(order.iter().map(|&o| s[o as usize] as usize).collect())
            }
        };
        Ok(CentredFit {
            key: a.text("key")?.to_owned(),
            shape,
        })
    }
}

impl Stage for CentredFit {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let Some(shape) = &self.shape else {
            return Ok(());
        };
        let Entry::Array { data, bool } = s.remove(&self.key)? else {
            return Err(Error::Type(format!(
                "CentredFit fits the array field {:?}, which is not one",
                self.key
            )));
        };
        if data.ndim() != shape.len() {
            return Err(Error::Value(format!(
                "CentredFit: {:?} has {} axes, the target shape {shape:?} has {}",
                self.key,
                data.ndim(),
                shape.len()
            )));
        }
        let maps = data
            .shape()
            .iter()
            .zip(shape)
            .map(|(&src, &dst)| centred_fit_map(src, dst))
            .collect();
        let fitted = gathered(&data, maps, &vec![0; data.itemsize()], ctx.threads)?;
        s.insert_array(&self.key, fitted, bool);
        Ok(())
    }
}
