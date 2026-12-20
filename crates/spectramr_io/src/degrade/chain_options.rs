//! A chain link's options, checked once at construction as a single call would check them: the
//! kinds a kwarg may take, the names the axis declares (`Type`, as the binder's signature check)
//! and the kernel's own reads of them (`Bound::check_opts`, which refuses before any data).

use super::chain_check::ChainError;
use super::check_option_kinds;
use super::table::{self, Kernel, Source};
use crate::core::error::Error;
use crate::core::meta::Meta;

/// The refusals a call to `axis` with `options` would make on them alone.
pub(super) fn check_options(axis: &str, options: &[(String, Meta)]) -> Result<(), ChainError> {
    let op = table::lookup(Source::Registry, axis)?;
    check_option_kinds(options)?;
    if let Some((k, _)) = options
        .iter()
        .find(|(k, _)| !op.names().contains(&k.as_str()))
    {
        return Err(Error::Type(format!(
            "axis {axis:?} rejects axis_kwargs [{k:?}]: unexpected keyword argument {k:?}"
        ))
        .into());
    }
    match op.kernel {
        Kernel::Bound(b) => b.check_opts(options).map_err(ChainError::Other),
        Kernel::Twin => Ok(()),
    }
}
