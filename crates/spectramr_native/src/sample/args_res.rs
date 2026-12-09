//! The resource channel of `Args`: tensors and core handles a call carries beside its values.
//! They are excluded from the plan digest and refused by the rules the values obey (unknown,
//! missing, wrong type, unread), by option name. Pure Rust, no Python types.
//! Peak memory: arrays are views or shared buffers, a handle is one `Arc`.

use super::super::super::core::refusal::{Class, Refusal};
use super::super::array::Array;
use super::{Args, Ty};
use std::any::Any;
use std::sync::Arc;

/// One resource a call carries.
#[derive(Clone)]
pub enum Res {
    Array(Array<'static>),
    /// Tensors by image name.
    Arrays(Vec<(String, Array<'static>)>),
    /// Tensors in the order given.
    ArrayList(Vec<Array<'static>>),
    Core(Arc<dyn Any + Send + Sync>),
}

impl std::fmt::Debug for Res {
    /// Shape and dtype or type only, as a provenance record keeps them.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label())
    }
}

impl Res {
    pub(super) fn fits(&self, ty: Ty) -> bool {
        matches!(
            (self, ty),
            (Res::Array(_), Ty::Array)
                | (Res::Arrays(_), Ty::Arrays)
                | (Res::ArrayList(_), Ty::ArrayList)
                | (Res::Core(_), Ty::Core)
        )
    }

    pub(super) fn label(&self) -> String {
        match self {
            Res::Array(a) => format!("a tensor {:?} {}", a.shape(), a.dtype().name()),
            Res::Arrays(m) => format!("tensors for {} images", m.len()),
            Res::ArrayList(l) => format!("a list of {} tensors", l.len()),
            Res::Core(_) => "a core handle".into(),
        }
    }
}

impl<'a> Args<'a> {
    fn resource(&self, k: &'static str, want: Ty) -> Result<Option<&'a Res>, Refusal> {
        match self.spec.opt(k) {
            Some(o) if o.ty == want => {}
            _ => {
                let rule = format!("is not declared as {} by its spec", want.label());
                return Err(self.spec.option(k, rule));
            }
        }
        self.read.borrow_mut().push(k);
        match self.res.iter().find(|(n, _)| n == k) {
            Some((_, r)) => Ok(Some(r)),
            None if self.spec.opt(k).is_some_and(|o| o.required) => {
                Err(self.spec.option(k, "is required and was not given".into()))
            }
            None => Ok(None),
        }
    }

    /// The tensor option `k`, when it was given.
    pub fn array(&self, k: &'static str) -> Result<Option<&'a Array<'static>>, Refusal> {
        Ok(self.resource(k, Ty::Array)?.and_then(|r| match r {
            Res::Array(a) => Some(a),
            _ => None,
        }))
    }

    /// The per-image tensors of option `k`, when they were given.
    pub fn arrays(
        &self,
        k: &'static str,
    ) -> Result<Option<&'a [(String, Array<'static>)]>, Refusal> {
        Ok(self.resource(k, Ty::Arrays)?.and_then(|r| match r {
            Res::Arrays(m) => Some(m.as_slice()),
            _ => None,
        }))
    }

    /// The ordered tensors of option `k`, when they were given.
    pub fn array_list(&self, k: &'static str) -> Result<Option<&'a [Array<'static>]>, Refusal> {
        Ok(self.resource(k, Ty::ArrayList)?.and_then(|r| match r {
            Res::ArrayList(l) => Some(l.as_slice()),
            _ => None,
        }))
    }

    /// The core handle of option `k` as a `T`; a handle of another type is refused.
    pub fn core<T: Any + Send + Sync>(&self, k: &'static str) -> Result<Option<Arc<T>>, Refusal> {
        let Some(Res::Core(c)) = self.resource(k, Ty::Core)? else {
            return Ok(None);
        };
        Arc::clone(c).downcast::<T>().map(Some).map_err(|_| {
            let text = format!(
                "{} option {k}: the handle is not a {}",
                self.spec.name,
                std::any::type_name::<T>()
            );
            Refusal::owner(Class::Type, text)
        })
    }
}
