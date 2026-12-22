//! The kernels that look at neighbours, and V-SHARP's selection.

use super::{Dims, PI, arg, voxels, wrap};
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};

/// The wrapped forward difference of the phase from voxel `v` along the axis of stride `s`.
fn diff(z: &[C32], v: usize, s: usize) -> f64 {
    wrap(wrap(arg(z[v + s])) - wrap(arg(z[v])))
}

fn position(d: Dims, v: usize) -> ([usize; 3], [usize; 3]) {
    (
        [v / (d[1] * d[2]), v / d[2] % d[1], v % d[2]],
        [d[1] * d[2], d[2], 1],
    )
}

pub fn wrapped_div(s: &CpuSpace, d: Dims, z: &[C32], y: &mut [C32]) -> Result<()> {
    let n = voxels(d);
    same("volumes", z.len(), y.len())?;
    s.each(y, |i, at, chunk| {
        let z = &z[i * n..][..n];
        for (k, out) in chunk.iter_mut().enumerate() {
            let v = at + k - i * n;
            let (q, stride) = position(d, v);
            let mut sum = 0.0;
            for a in 0..3 {
                if q[a] + 1 < d[a] {
                    sum -= diff(z, v, stride[a]);
                }
                if q[a] > 0 {
                    sum += diff(z, v - stride[a], stride[a]);
                }
            }
            *out = C32::new(sum as f32, 0.0);
        }
    })
}

pub fn residues(s: &CpuSpace, d: Dims, z: &[C32], y: &mut [C32]) -> Result<()> {
    let n = voxels(d);
    same("volumes", z.len(), y.len())?;
    s.each(y, |i, at, chunk| {
        let z = &z[i * n..][..n];
        for (k, out) in chunk.iter_mut().enumerate() {
            let v = at + k - i * n;
            let (q, stride) = position(d, v);
            let mut count = 0u32;
            // Each face (a, b) of the voxel: along a, along b one step further, and back.
            for (a, b) in [(2, 1), (2, 0), (1, 0)] {
                if q[a] + 1 >= d[a] || q[b] + 1 >= d[b] {
                    continue;
                }
                let (sa, sb) = (stride[a], stride[b]);
                let loop_sum = diff(z, v, sa) + diff(z, v + sa, sb)
                    - diff(z, v + sb, sa)
                    - diff(z, v, sb);
                count += u32::from(loop_sum.abs() > PI);
            }
            *out = C32::new(count as f32, 0.0);
        }
    })
}

pub fn vsharp(
    s: &CpuSpace,
    conv: &[C32],
    field: &[C32],
    left: &mut [C32],
    local: &mut [C32],
) -> Result<()> {
    same("volumes", conv.len(), left.len())?;
    same("volumes", field.len(), left.len())?;
    // The sphere lies inside the region, a test of the convolution of the region left.
    let inside = |e: usize| f64::from(conv[e].im) > 0.999;
    s.each(local, |_, at, chunk| {
        for (k, out) in chunk.iter_mut().enumerate() {
            let e = at + k;
            if inside(e) && left[e].re > 0.5 && f64::from(out.re).abs() < 1e-10 {
                let v = f64::from(field[e].re)
                    - f64::from(conv[e].re) / (f64::from(conv[e].im) + 1e-8);
                *out = C32::new(v as f32, 1.0);
            }
        }
    })?;
    s.each(left, |_, at, chunk| {
        for (k, out) in chunk.iter_mut().enumerate() {
            if inside(at + k) {
                *out = C32::default();
            }
        }
    })
}
