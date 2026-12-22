//! The include/exclude check of a single-output device call.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::args::{Args, Spec};
use super::super::stage::{SELECT_OPTIONS, select_of};
use super::Call;

const SPEC: Spec = Spec {
    name: "device call",
    options: &SELECT_OPTIONS,
};

/// A single-output call runs on `call.image` alone. The host stage leaves an image its
/// `include`/`exclude` deselect untouched, so such an item is refused instead of processed.
pub(super) fn check(call: &Call) -> Result<()> {
    for item in call.items {
        // The host's reader, so a value the host stage refuses is refused here too.
        let given = |k: &str| item.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        let lists = SELECT_OPTIONS.map(|o| (o.name.into(), given(o.name).unwrap_or(Meta::None)));
        if !select_of(&Args::new(&SPEC, &lists)?)?.has(call.image) {
            return Err(Error::Unsupported(format!(
                "{}: include/exclude deselect {:?}, the image this device call runs on; the host \
                 stage would leave it unchanged, so skip the call or name a selected image",
                call.name, call.image
            )));
        }
    }
    Ok(())
}
