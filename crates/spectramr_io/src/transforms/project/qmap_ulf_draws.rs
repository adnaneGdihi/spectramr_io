//! The draws of `SimulateULFFromQMaps` (`qmap_ulf`): per render, the thermal real and imaginary
//! standard normals in the owner's `(Z, C, X Y)` order and the tone uniforms `(Z, X J + C J)`,
//! either the owner's (parity) or read from the sample's Philox stream at counters disjoint per
//! render; the normals are read plane by plane, so the bytes do not depend on the thread count.
//! Peak memory: the tone uniforms, and per thread one plane of normals.

use super::super::super::core::error::{Error, Result};
use super::super::super::rng::Stream;

/// One render's draws: thermal real and imaginary normals and the tone uniforms.
#[derive(Clone, Debug, Default)]
pub struct UlfDraws {
    pub re: Vec<f32>,
    pub im: Vec<f32>,
    pub u: Vec<f32>,
}

/// A render's noise: the owner's draws, or the stream with the first counters of the real and
/// imaginary normals and the drawn tone uniforms.
pub enum Noise<'d> {
    Given(&'d UlfDraws),
    Drawn(Stream, u64, u64, Vec<f32>),
}

impl<'d> Noise<'d> {
    /// Render `r`'s draws of `n` normals each and `nu` uniforms: `given[r]`, else from `st`.
    pub fn of(
        given: Option<&'d [UlfDraws]>,
        st: Stream,
        r: usize,
        n: usize,
        nu: usize,
    ) -> Result<Self> {
        let Some(g) = given else {
            let mut u = vec![0.0; nu];
            st.fill_uniform_f32((r * nu) as u64, &mut u)?;
            let base = (2 * r * n) as u64;
            return Ok(Noise::Drawn(st, base, base + n as u64, u));
        };
        let d = g
            .get(r)
            .ok_or_else(|| Error::Value(format!("given draws have no render {r}")))?;
        if d.re.len() != n || d.im.len() != n || d.u.len() != nu {
            return Err(Error::Value(format!(
                "given draws of render {r}: {} + {} normals and {} uniforms, want {n} + {n} and \
                 {nu}",
                d.re.len(),
                d.im.len(),
                d.u.len()
            )));
        }
        Ok(Noise::Given(d))
    }

    /// The real and imaginary normals of the plane starting at `at`, drawn into `re`, `im`.
    pub fn plane<'a>(
        &'a self,
        at: usize,
        re: &'a mut [f32],
        im: &'a mut [f32],
    ) -> Result<(&'a [f32], &'a [f32])> {
        match self {
            Noise::Given(d) => Ok((&d.re[at..][..re.len()], &d.im[at..][..im.len()])),
            Noise::Drawn(st, r0, i0, _) => {
                st.fill_normal_f32(r0 + at as u64, re)?;
                st.fill_normal_f32(i0 + at as u64, im)?;
                Ok((re, im))
            }
        }
    }

    pub fn uniforms(&self) -> &[f32] {
        match self {
            Noise::Given(d) => &d.u,
            Noise::Drawn(.., u) => u,
        }
    }
}
