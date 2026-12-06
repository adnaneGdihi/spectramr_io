//! `SequenceCollateStrategy`: sequences `(L_k, *rest)` truncated to `max_length` and padded at
//! the end to the batch's longest, with `pad_token_id` (`zeros`) or the last kept token
//! (`repeat`); an attention mask of the kept positions; `lengths` as the items carried them
//! (before truncation, as the owner reports them). One gather per item into its slot.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). Peak memory: one row map
//! per item.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::gather::FILL;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::column::{Column, Place};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SequenceOptions {
    pub repeat: bool,
    pub max_length: Option<usize>,
    pub pad_token_id: i64,
}

impl SequenceOptions {
    /// The owner's arguments; an unknown mode (which the owner refuses only once an item needs
    /// padding) and a negative `max_length` raise here.
    pub fn new(padding_mode: &str, max_length: Option<i64>, pad_token_id: i64) -> Result<Self> {
        let repeat = match padding_mode {
            "zeros" => false,
            "repeat" => true,
            other => return Err(Error::Value(format!("Unknown padding mode: {other}"))),
        };
        let max_length = match max_length {
            Some(m) if m < 0 => {
                return Err(Error::Value(format!(
                    "max_length must be non-negative or None, got {m}"
                )));
            }
            m => m.map(|m| m as usize),
        };
        Ok(SequenceOptions {
            repeat,
            max_length,
            pad_token_id,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SequencePlan {
    pub col: Column,
    /// Kept positions per item: the attention mask's ones.
    pub kept: Vec<usize>,
    /// Each item's length as given.
    pub lengths: Vec<usize>,
    pub max_len: usize,
}

pub fn plan(shapes: &[&[usize]], o: &SequenceOptions) -> Result<SequencePlan> {
    if shapes.iter().any(|s| s.is_empty()) {
        return Err(Error::Type("len() of a 0-d tensor".into()));
    }
    let lengths: Vec<usize> = shapes.iter().map(|s| s[0]).collect();
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let max_len = o.max_length.map_or(longest, |m| m.min(longest));
    let mut finals = Vec::with_capacity(shapes.len());
    let mut places = Vec::with_capacity(shapes.len());
    let mut kept = Vec::with_capacity(shapes.len());
    for s in shapes {
        let keep = s[0].min(max_len);
        let pad = max_len - keep;
        // `seq[-1:]` of an empty sequence repeats nothing, so the owner's stack sees length 0.
        let rows = if o.repeat && keep == 0 { 0 } else { max_len };
        let mut f = s.to_vec();
        f[0] = rows;
        finals.push(f);
        kept.push(keep);
        if keep == s[0] && pad == 0 {
            places.push(Place::copy());
            continue;
        }
        let tail = if o.repeat { keep as isize - 1 } else { FILL };
        let mut maps: Vec<Vec<isize>> = s.iter().map(|&d| (0..d as isize).collect()).collect();
        maps[0] = (0..keep as isize)
            .chain(std::iter::repeat_n(tail, if rows == 0 { 0 } else { pad }))
            .collect();
        places.push(Place::gather(maps));
    }
    stackable(Stacked::Tensors, &[], &finals)?;
    Ok(SequencePlan {
        col: Column {
            slot: finals[0].clone(),
            places,
            merge_leading: false,
        },
        kept,
        lengths,
        max_len,
    })
}
