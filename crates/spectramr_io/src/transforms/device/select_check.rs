//! The include/exclude check of a single-output device call.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::stage::Select;
use super::Call;

/// A single-output call runs on `call.image` alone. The host stage leaves an image its
/// `include`/`exclude` deselect untouched, so such an item is refused instead of processed.
pub(super) fn check(call: &Call) -> Result<()> {
    let texts = |o: &[(String, Meta)], k: &str| match o.iter().find(|(n, _)| n == k)?.1 {
        Meta::List(ref v) | Meta::Tuple(ref v) => Some(
            v.iter()
                .filter_map(|m| match m {
                    Meta::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    };
    for o in call.items {
        let select = Select {
            include: texts(o, "include"),
            exclude: texts(o, "exclude"),
        };
        if !select.has(call.image) {
            return Err(Error::Unsupported(format!(
                "{}: include/exclude deselect {:?}, the image this device call runs on; the host \
                 stage would leave it unchanged, so skip the call or name a selected image",
                call.name, call.image
            )));
        }
    }
    Ok(())
}
