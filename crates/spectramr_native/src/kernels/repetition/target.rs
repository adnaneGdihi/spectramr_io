//! The value of a computed NEX target (`_nex_target` past its decisions), over a group's
//! repetitions in served order (the input first). One owner for both M4Raw routes: the family's
//! single-contrast `target` and the head stage `RepetitionTarget`.
//!
//! - [`Nex::Mean`]: the mean of the kept repetitions (one kept: that repetition itself, copied);
//! - [`Nex::AlignedMean`]: the mean of each kept repetition phase-aligned onto the input;
//! - [`Nex::Pair`]: served repetition `j` phase-aligned onto the input.
//!
//! `exclude` keeps every repetition but the input. `aligned(j)` gives served repetition `j`
//! phase-aligned onto the input, so a caller that shares alignments with other outputs keeps them.
//! Bitwise the family's arithmetic before M8d-3. Peak memory: the kept alignments and one output.

use super::super::super::core::error::Result;
use super::super::math::Real;
use super::mean;
use num_complex::Complex;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nex {
    Mean,
    AlignedMean,
    Pair(usize),
}

pub type Aligned<T> = Rc<Vec<Complex<T>>>;

pub fn value<T: Real>(
    nex: Nex,
    reps: &[&[Complex<T>]],
    exclude: bool,
    aligned: &mut dyn FnMut(usize) -> Result<Aligned<T>>,
) -> Result<Aligned<T>> {
    let n = reps.len();
    let kept = if exclude { 1..n } else { 0..n };
    Ok(match nex {
        Nex::Pair(j) => aligned(j)?,
        Nex::Mean if kept.len() == 1 => Rc::new(reps[kept.start].to_vec()),
        Nex::Mean => {
            let views: Vec<&[Complex<T>]> = kept.map(|j| reps[j]).collect();
            Rc::new(mean(&views)?)
        }
        Nex::AlignedMean => {
            let all = kept.map(|j| aligned(j)).collect::<Result<Vec<_>>>()?;
            Rc::new(mean(&all.iter().map(|a| a.as_slice()).collect::<Vec<_>>())?)
        }
    })
}
