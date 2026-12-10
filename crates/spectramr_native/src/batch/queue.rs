//! The patch queue's bookkeeping (`data/volumes/patch_queue.py`), generic over the patch type.
//!
//! A fill takes the remainder carried from the last one, then whole visits (each the patch list
//! `next_visit` returns, with its subject pass) until `max_length` patches are held or every
//! subject of the pass has been visited; the patches of a visit that do not fit are carried into
//! the next fill. A fill then shuffles in `draw_scope("queue.shuffle", pass_index=fill)`, the
//! scope's first `"Queue.shuffle_patches"` draw, keyed by `root` (the seed active when the fill
//! starts); the list is reversed and popped from the end. Peak memory: `max_length` patches plus
//! one visit's remainder.

use super::super::core::error::Error;
use super::super::rng::scope::{DrawKey, Missing};
use super::super::transforms::stage::StageCtx;

/// The queue's state; the binding pickles it field by field.
pub struct Queue<T> {
    pub patches: Vec<T>,
    pub carry: Vec<T>,
    /// Subjects visited in the current subject pass, and that pass's index.
    pub sampled: usize,
    pub subject_pass: i64,
    pub fill_index: i64,
}

impl<T> Default for Queue<T> {
    fn default() -> Self {
        Queue {
            patches: Vec::new(),
            carry: Vec::new(),
            sampled: 0,
            subject_pass: -1,
            fill_index: 0,
        }
    }
}

/// One fill's inputs besides the visits.
pub struct Fill {
    pub num_subjects: usize,
    /// The shuffle's key root: the scope seed when the fill starts, or why there is none.
    pub root: Result<String, Missing>,
    pub max_length: usize,
    pub shuffle: bool,
}

impl<T> Queue<T> {
    /// Fill from `next_visit` (see the module doc), shuffle, and reverse for popping.
    pub fn refill<E>(
        &mut self,
        how: Fill,
        mut next_visit: impl FnMut() -> Result<(Vec<T>, i64), E>,
        to_err: impl Fn(Error) -> E,
    ) -> Result<(), E> {
        self.patches.append(&mut self.carry);
        loop {
            let (visit, pass) = next_visit()?;
            // A new subject pass restarts the count.
            if pass != self.subject_pass {
                self.subject_pass = pass;
                self.sampled = 0;
            }
            let free = how.max_length.saturating_sub(self.patches.len());
            for (k, p) in visit.into_iter().enumerate() {
                if k < free {
                    self.patches.push(p);
                } else {
                    self.carry.push(p);
                }
            }
            self.sampled += 1;
            if self.patches.len() >= how.max_length || self.sampled >= how.num_subjects {
                break;
            }
        }
        if how.shuffle {
            self.shuffle(how.root).map_err(to_err)?;
        }
        self.fill_index += 1;
        self.patches.reverse();
        Ok(())
    }

    fn shuffle(&mut self, root: Result<String, Missing>) -> Result<(), Error> {
        let key = root.map(|root| DrawKey {
            root,
            pass: self.fill_index,
            sample: "queue.shuffle".into(),
        });
        let stream = StageCtx::new(key, 0, 1).scope_stream_at("Queue.shuffle_patches", 0)?;
        let mut order = vec![0u64; self.patches.len()];
        stream.permutation_into(0, &mut order)?;
        let mut old: Vec<Option<T>> = self.patches.drain(..).map(Some).collect();
        self.patches = order
            .iter()
            .map(|&i| old[i as usize].take().expect("a permutation"))
            .collect();
        Ok(())
    }
}
