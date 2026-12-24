//! The weights of the reference lines of `epi_ghost`.

use crate::core::error::{Error, Result};

/// The polarities of the reference lines times their weights, which give both polarities one mean
/// echo time: binomial for alternating lines, equal for an order that is balanced as it is. Two
/// lines cannot be balanced.
pub(super) fn line_weights(polarity: Vec<f64>) -> Result<Vec<f64>> {
    let n = polarity.len();
    let balance: f64 = (polarity.iter().enumerate())
        .map(|(l, &p)| {
            let same = polarity.iter().filter(|&&q| q == p).count();
            p * l as f64 / same as f64
        })
        .sum();
    let weights = if polarity.windows(2).all(|p| p[0] != p[1]) {
        binomial(n)
    } else if balance.abs() < 1e-9 || n == 2 {
        vec![1.0 / n as f64; n]
    } else {
        return Err(Error::Value(format!(
            "epi_ghost: reference_polarity {polarity:?} does not give both polarities the same \
             mean echo time; alternate them"
        )));
    };
    Ok(polarity.iter().zip(weights).map(|(p, w)| p * w).collect())
}

/// `C(n - 1, l) / 2^(n - 1)` of every `l < n`.
fn binomial(n: usize) -> Vec<f64> {
    let mut row = vec![1.0];
    for _ in 1..n {
        let half = |k: usize| row.get(k).map_or(0.0, |v| 0.5 * v);
        row = (0..=row.len())
            .map(|k| half(k) + k.checked_sub(1).map_or(0.0, half))
            .collect();
    }
    row
}
