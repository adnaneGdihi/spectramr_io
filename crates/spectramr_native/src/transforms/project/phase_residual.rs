//! `PhaseResidualTransform` (`data/transforms/phase_residual.py:48`). The owner low-passes the
//! unit phasor with `avg_pool2d(unit.real.unsqueeze(0), ...)` (`phase_residual.py:92`) on a
//! `(C', X, Y, Z)` tensor: the unsqueezed input is 5-D and torch's `avg_pool2d` takes 3-D or 4-D,
//! so every image the owner reads (always 4-D, on the torchio and `volumes` backends) raises
//! `RuntimeError` before anything is written (owner defect, reproduced; checked on both backends).
//! `C'` is `C` for a complex image or an odd real channel count, `C / 2` for an even one (the
//! owner's `(real, imag)` pairing). An integer image raises `torch.complex`'s error first, as the
//! owner's. Keys not in the subject are skipped, as the owner's.
//!
//! Equivalence: the owner's error type and text on every dtype it reads; float16, bfloat16 and
//! other dtypes the plane does not hold as torch names them raise by name. No draws, no output.
//! Peak memory: none.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx};

pub struct PhaseResidual {
    /// The owner's `kernel_size` (positive and odd, checked at construction).
    pub kernel_size: usize,
    pub keys: Vec<String>,
    pub output_key: String,
}

/// torch's `ScalarType` name of an integer or bool dtype.
fn torch_int_name(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::U8 => "Byte",
        DType::I8 => "Char",
        DType::I16 => "Short",
        DType::U16 => "UInt16",
        DType::I32 => "Int",
        DType::I64 => "Long",
        DType::Bool => "Bool",
        _ => return None,
    })
}

impl Stage for PhaseResidual {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for key in &self.keys {
            if !s.contains(key) {
                continue;
            }
            let x = s.image(key)?.data();
            let sh = x.shape();
            if sh.len() < 3 {
                continue;
            }
            if sh.len() != 4 {
                return Err(Error::Value(format!(
                    "PhaseResidualTransform on the plane reads (C, X, Y, Z) images; {key:?} has \
                     shape {sh:?}"
                )));
            }
            let c = match x.dtype() {
                DType::C64 | DType::C128 => sh[0],
                DType::F32 | DType::F64 if sh[0] % 2 == 0 => sh[0] / 2,
                DType::F32 | DType::F64 => sh[0],
                d => {
                    return Err(match torch_int_name(d) {
                        Some(n) => Error::Runtime(format!(
                            "Expected both inputs to be Half, Float or Double tensors but got \
                             {n} and {n}"
                        )),
                        None => Error::Type(format!(
                            "PhaseResidualTransform on the plane reads float32, float64, \
                             complex64, complex128 or integer images, not torch.{}",
                            d.name()
                        )),
                    });
                }
            };
            let mut got = vec![1, c];
            got.extend_from_slice(&sh[1..]);
            return Err(Error::Runtime(format!(
                "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input, \
                 but got:{got:?}"
            )));
        }
        Ok(())
    }
}
