//! The kernels that look at neighbours, and V-SHARP's selection.

use super::{Dims, PI, voxels, wrap};
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};

/// An f64 held in a complex64 element, bit for bit, and back.
pub fn held(v: f64) -> C32 {
    let b = v.to_bits();
    C32::new(f32::from_bits(b as u32), f32::from_bits((b >> 32) as u32))
}

pub fn value(c: C32) -> f64 {
    f64::from_bits(u64::from(c.re.to_bits()) | u64::from(c.im.to_bits()) << 32)
}

/// The wrapped forward difference of the phase from voxel `v` along the axis of stride `s`.
fn diff(phi: &[C32], v: usize, s: usize) -> f64 {
    wrap(value(phi[v + s]) - value(phi[v]))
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
                let loop_sum =
                    diff(z, v, sa) + diff(z, v + sa, sb) - diff(z, v + sb, sa) - diff(z, v, sb);
                count += u32::from(loop_sum.abs() > PI);
            }
            *out = C32::new(count as f32, 0.0);
        }
    })
}

pub fn vsharp(
    s: &CpuSpace,
    (conv, field): (&[C32], &[C32]),
    left: &mut [C32],
    local: &mut [C32],
    inside: f64,
) -> Result<()> {
    same("volumes", conv.len(), left.len())?;
    same("volumes", field.len(), left.len())?;
    let taken = |e: usize| f64::from(conv[e].im) > inside && left[e].re > 0.5;
    s.each(local, |_, at, chunk| {
        for (k, out) in chunk.iter_mut().enumerate() {
            let e = at + k;
            if taken(e) {
                let mean = f64::from(conv[e].re) / f64::from(conv[e].im);
                *out = C32::new((f64::from(field[e].re) - mean) as f32, 1.0);
            }
        }
    })?;
    s.each(left, |_, at, chunk| {
        for (k, out) in chunk.iter_mut().enumerate() {
            if local[at + k].im != 0.0 {
                *out = C32::default();
            }
        }
    })
}
