//! `torch.linspace` in float32, shared by the mask trajectories, the degradations and the
//! synthetic generators (V38: a generic grid does not belong to `masks/traj.rs`).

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
