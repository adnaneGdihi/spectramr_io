//! The include/exclude check of a single-output device call.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::args::{Args, Spec};
use super::super::stage::{SELECT_OPTIONS, select_of};
use super::default_select;

const SPEC: Spec = Spec {
    name: "device call",
    options: &SELECT_OPTIONS,
};

/// A single-output call runs on `image` alone. The host stage leaves an image its
/// `include`/`exclude` deselect untouched, so such an item is refused instead of processed.
pub fn check(name: &str, image: &str, items: &[Vec<(String, Meta)>]) -> Result<()> {
    let declared = SELECT_OPTIONS.map(|o| o.name);
    for item in items {
        let given =
            |(n, v): &&(String, Meta)| declared.contains(&n.as_str()) && !matches!(v, Meta::None);
        // The host's reader, so a value the host stage refuses is refused here too.
        let mut lists: Vec<_> = item.iter().filter(given).cloned().collect();
        if lists.is_empty() {
            continue;
        }
        default_select(&mut lists, &declared);
        if !select_of(&Args::new(&SPEC, &lists)?)?.has(image) {
            return Err(Error::Unsupported(format!(
                "{name}: include/exclude deselect {image:?}, the image this device call runs on; \
                 the host stage would leave it unchanged, so skip the call or name a selected image"
            )));
        }
    }
    Ok(())
}
