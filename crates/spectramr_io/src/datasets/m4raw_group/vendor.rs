//! `vendor_ids` of the M4Raw family (`VendorTaggedDataset`, `data/datasets/vendor_tagging.py`).
//! With the option on, every entry carries an int `vendor_id` stamp the shell computed from the
//! manifest's `vendor` field, and the item serves it last (an int64 0-d tensor), after the stamps
//! the routes insert themselves. An entry without one raises the owner's `KeyError` text at index
//! build, not at the item; a stamp with the option off raises, so a vendor is never served unstated.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::Meta;
use super::super::index::Entry;
use super::super::item::Item;
use super::super::options::Options;

const STAMP: &str = "vendor_id";

/// Whether the index serves a vendor id with each item.
pub(super) fn parse(o: &Options<'_>) -> Result<bool> {
    Ok(o.given("vendor_ids") && o.flag("vendor_ids")?)
}

/// Every entry carries an int `vendor_id` when `on`, and none carries one when off.
pub(super) fn check(entries: &[Entry], on: bool) -> Result<()> {
    for e in entries {
        let stamp = e.meta.iter().find(|(k, _)| k == STAMP).map(|(_, m)| m);
        match (on, stamp) {
            (false, None) | (true, Some(Meta::Int(_))) => {}
            (false, Some(_)) => {
                return Err(Error::Value(format!(
                    "[M4Raw] {}: a {STAMP} stamp needs the option vendor_ids",
                    e.path
                )));
            }
            (true, None) => {
                return Err(Error::Key(format!(
                    "no vendor for {}; it is not in the split's manifest",
                    e.path
                )));
            }
            (true, Some(_)) => {
                return Err(Error::Value(format!(
                    "[M4Raw] {}: {STAMP} must be an int",
                    e.path
                )));
            }
        }
    }
    Ok(())
}

/// `item` with its `vendor_id` stamp moved to the end of the key order.
pub(super) fn last(mut item: Item) -> Item {
    if let Some(at) = item.order.iter().position(|k| k == STAMP) {
        let stamp = item.order.remove(at);
        item.order.push(stamp);
    }
    item
}
