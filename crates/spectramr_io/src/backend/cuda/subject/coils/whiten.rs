//! The body of `CoilWhitening` (`transforms::device::whiten`): the per-item basis on one
//! thread each (`wh_zca`), then one thread per output element for the mixing, the unit-RSS
//! maps, their magnitude and the identity. Workspace: the basis scratch (`6 C^2 + 3 C` complex
//! float64 per item), the complex64 whiteners `(B, C, C)` and the committed covariance.

use super::super::{Buffers, Dev, SizeCtx, aligned};
use super::{Coils, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch, input};

use crate::backend::cuda::runtime::common::BLOCK;

fn sizes(p: &Plan, b: usize) -> (usize, usize, usize) {
    let n = p.params[0] as usize;
    (
        aligned(b * (6 * n * n + 3 * n) * 16),
        aligned(b * n * n * 8),
        aligned(p.tables.len()),
    )
}

pub(in super::super) fn bytes(p: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    let (a, w, t) = sizes(p, batch(call)?);
    Ok(a + w + t)
}

fn tag(d: DType) -> Result<&'static str> {
    Ok(match d {
        DType::F32 => "f4",
        DType::F64 => "f8",
        DType::C64 => "c8",
        DType::C128 => "c16",
        d => return Err(Error::Type(format!("coil data of {}", d.name()))),
    })
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let g = Coils::new(dev)?;
    let b = batch(call)?;
    let n = p.params[0] as usize;
    let coils = p.params[1] as usize;
    let (maps, magnitude, noise) = (p.params[2], p.params[3], p.params[4] == 1.0);
    let (cov_kind, shared, eps, keep) = (p.params[5], p.params[6] == 1.0, p.params[7], p.params[8]);
    let (sa, sw, _) = sizes(p, b);
    let (scratch, whiten, table) = (dev.at(0), dev.at(sa), dev.at(sa + sw));
    let mut r = coils + usize::from(maps == -2.0);
    let cov = if shared {
        g.l.upload(table, &p.tables)?;
        table
    } else {
        bufs.inputs[r]
    };
    r += usize::from(noise);
    let keep_ptr = if keep == 1.0 { bufs.inputs[r] } else { 0 };
    let unwhiten = *bufs.outputs.last().expect("the unwhitener is an output");
    let mut a = [
        Arg::P(cov),
        Arg::U(cov_kind as u32),
        Arg::U(u32::from(shared)),
        Arg::P(keep_ptr),
        u(b),
        u(n),
        Arg::D(eps),
        Arg::P(scratch),
        Arg::P(whiten),
        Arg::P(unwhiten),
        Arg::P(bufs.status),
        Arg::P(bufs.aux(b)),
    ];
    g.run("wh_zca", b, 64, &mut a)?;
    for j in 0..coils {
        let t = input(call, &p.reads[j])?;
        let post = t.shape[2..].iter().product::<usize>();
        let real = !t.dtype.is_complex();
        let name = if matches!(t.dtype, DType::F32 | DType::C64) {
            "wh_mix_f4"
        } else {
            "wh_mix_f8"
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[j]),
            Arg::P(whiten),
            u(b),
            u(n),
            Arg::L(post as u64),
            Arg::U(u32::from(real)),
        ];
        g.run(name, b * n * post, BLOCK, &mut a)?;
    }
    let mut o = coils;
    if maps != -1.0 {
        let (src, dst) = if maps == -2.0 {
            o += 1;
            (bufs.inputs[coils], bufs.outputs[coils])
        } else {
            let i = maps as usize;
            (bufs.outputs[i], bufs.outputs[i])
        };
        let m = input(
            call,
            if maps == -2.0 {
                &p.reads[coils]
            } else {
                &p.reads[maps as usize]
            },
        )?;
        let (mc, post) = (m.shape[1], m.shape[2..].iter().product::<usize>());
        let mut a = [Arg::P(src), Arg::P(dst), u(mc), Arg::L(post as u64), u(b)];
        g.run(
            &format!("wh_unit_{}", tag(m.dtype)?),
            b * post,
            BLOCK,
            &mut a,
        )?;
        if magnitude >= 0.0 {
            let total = b * mc * post;
            if magnitude == 1.0 {
                g.l.copy(bufs.outputs[o], dst, total * m.dtype.size())?;
            } else {
                let name = if m.dtype == DType::C64 {
                    "wh_abs_c8"
                } else {
                    "wh_abs_c16"
                };
                let mut a = [Arg::P(dst), Arg::P(bufs.outputs[o]), Arg::L(total as u64)];
                g.run(name, total, BLOCK, &mut a)?;
            }
            o += 1;
        }
    }
    if noise {
        let mut a = [
            Arg::P(bufs.outputs[o]),
            Arg::U(input(call, "noise_covariance").map(|t| kind_of(t.dtype))?),
            Arg::P(keep_ptr),
            u(b),
            u(n),
        ];
        g.run("wh_eye", b * n * n, BLOCK, &mut a)?;
    }
    Ok(())
}

fn kind_of(d: DType) -> u32 {
    match d {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::C64 => 2,
        _ => 3,
    }
}
