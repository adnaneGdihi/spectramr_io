//! One-axis index helpers shared by masks, coils, degradations and generators: torch's float32
//! `linspace` and the centred window. Pure functions of their arguments; bitwise by construction.

use std::ops::Range;

/// `torch.linspace(start, end, steps)` in float32: torch 2.13's CPU kernel contracts
/// `start + step * i` (and `end - step * j` past the half) into one fused multiply-add.
pub fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / steps.saturating_sub(1) as f32;
    let half = steps / 2;
    (0..steps)
        .map(|i| {
            if i < half {
                step.mul_add(i as f32, start)
            } else {
                (-step).mul_add((steps - i - 1) as f32, end)
            }
        })
        .collect()
}

/// The centred window `[n // 2 - a // 2, + a)` of `a = min(k, n)` bins on an axis of `n`
/// (`espirit_acs_window`, the kept-measurement check, `KSpaceTruncation`, `coils::compress::band`).
pub fn centred(n: usize, k: usize) -> Range<usize> {
    let a = k.min(n);
    let start = n / 2 - a / 2;
    start..start + a
}
