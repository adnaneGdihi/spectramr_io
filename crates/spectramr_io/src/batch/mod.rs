//! L6 batch (RULING.md 2026-12-07, section 2): from items to batches. `run` holds the loader's
//! pass and the item path's per-batch loop, `queue` the patch queue's fills, `visit` a queue
//! visit's patch draws and crops, `shard` a data-parallel rank's share of an epoch order, `balance` and `balance_run` the plan and walk of a multi-domain
//! loader; the binding (`py/`) only supplies what one sample is (lift,
//! chain run, collate or visit) and converts arguments. Nothing here names Python.

pub mod balance;
pub mod balance_run;
pub mod queue;
pub mod run;
pub mod shard;
pub mod visit;

#[cfg(test)]
#[path = "tests_balance.rs"]
mod tests_balance;
#[cfg(test)]
#[path = "tests_balance_plan.rs"]
mod tests_balance_plan;
#[cfg(test)]
#[path = "tests_queue.rs"]
mod tests_queue;
#[cfg(test)]
#[path = "tests_run.rs"]
mod tests_run;
#[cfg(test)]
#[path = "tests_shard.rs"]
mod tests_shard;
#[cfg(test)]
#[path = "tests_visit.rs"]
mod tests_visit;
