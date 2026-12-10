//! L6 batch (RULING.md 2026-12-07, section 2): from items to batches. `run` holds the loader's
//! pass and the item path's per-batch loop; the binding (`py/`) only supplies what one sample is
//! (lift, chain run, collate or visit) and converts arguments. Nothing here names Python.

pub mod run;

#[cfg(test)]
#[path = "tests_run.rs"]
mod tests_run;
