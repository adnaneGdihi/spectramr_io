//! `GraphEncodingTransform` (`data/transforms/graph_transform.py:21`): each slice of a grid k-space
//! `(C, H, W, D)` becomes `N = H*W` node rows `[Re, Im, Kx, Ky, DCF]` with DCF 1. `C == 1` pads a
//! zero imaginary channel, `C > 2` keeps the first two. The rows of all slices stack to
//! `(D, N', 5)` and land as the flat array `graph_nodes`, beside the ints `graph_k_neighbors`,
//! `graph_h`, `graph_w`. No neighbour search and no graph object: `k_neighbors` is only stored
//! (the model builds its own kNN, `models/generators/graph_unet_generator.py`).
//!
//! Coordinates are `torch.linspace(-1, 1, n)` in float32 (`masks::traj::linspace_f32`), or
//! `arange(n)` when `normalize_coords` is off. Above `max_nodes` a slice keeps the first
//! `max_nodes` entries of a permutation of its nodes, drawn from the owner's per-sample key
//! `(run_seed, file_id, slice_index)` with slice `d` at permutation index `d`. That draw is the
//! owner's `torch.randperm` in distribution only (a Philox stream), so the subsample is not
//! bitwise. Output dtype is torch's promotion with the float32 coordinates: float32 and float64
//! stay, complex stays complex (its coordinates are complex with a zero imaginary part, as the
//! owner's `cat` makes them), and integers become float32. Peak memory: the output, plus one copy
//! of it while slices are joined.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::map_runs;
use super::super::super::masks::traj::linspace_f32;
use super::super::super::rng::Stream;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

/// Columns of a node row: Re, Im, Kx, Ky, DCF.
const NODE: usize = 5;

/// An output element: a real or complex float, built from a coordinate or DCF value.
pub trait Node: PlaneElem + Copy {
    fn real(v: f64) -> Self;
}

impl Node for f32 {
    fn real(v: f64) -> Self {
        v as f32
    }
}

impl Node for f64 {
    fn real(v: f64) -> Self {
        v
    }
}

impl Node for Complex<f32> {
    fn real(v: f64) -> Self {
        Complex::new(v as f32, 0.0)
    }
}

impl Node for Complex<f64> {
    fn real(v: f64) -> Self {
        Complex::new(v, 0.0)
    }
}

pub struct GraphEncoding {
    pub k_neighbors: i64,
    pub max_nodes: i64,
    pub normalize_coords: bool,
    pub run_seed: Option<i64>,
}

/// `(C, H, W, D)` of the k-space image.
#[derive(Clone, Copy)]
struct Dims {
    c: usize,
    h: usize,
    w: usize,
    d: usize,
}

/// Node order of one slice: all `n` nodes, or the first `keep` of the slice's permutation.
fn order(n: usize, keep: usize, perm: Option<Stream>, slice: usize) -> Result<Vec<usize>> {
    match perm {
        None => Ok((0..n).collect()),
        Some(st) => {
            let mut p = vec![0u64; n];
            st.permutation_into(slice as u64, &mut p)?;
            Ok(p[..keep].iter().map(|&q| q as usize).collect())
        }
    }
}

/// The `keep` node rows of every slice in `slices`, in slice order.
fn encode_run<S: Copy, T: Node>(
    v: &[S],
    dims: Dims,
    normalize: bool,
    keep: usize,
    perm: Option<Stream>,
    slices: &[usize],
    conv: fn(S) -> T,
) -> Result<Vec<T>> {
    let Dims { c, h, w, d } = dims;
    let kx: Vec<f32> = if normalize {
        linspace_f32(-1.0, 1.0, w)
    } else {
        (0..w).map(|i| i as f32).collect()
    };
    let ky: Vec<f32> = if normalize {
        linspace_f32(-1.0, 1.0, h)
    } else {
        (0..h).map(|i| i as f32).collect()
    };
    let mut out = Vec::with_capacity(slices.len() * keep * NODE);
    for &dd in slices {
        for q in order(h * w, keep, perm, dd)? {
            let (hi, wi) = (q / w, q % w);
            let at = |ch: usize| conv(v[((ch * h + hi) * w + wi) * d + dd]);
            let im = if c >= 2 { at(1) } else { T::real(0.0) };
            out.extend([
                at(0),
                im,
                T::real(f64::from(kx[wi])),
                T::real(f64::from(ky[hi])),
                T::real(1.0),
            ]);
        }
    }
    Ok(out)
}

impl GraphEncoding {
    /// The `(D, N', 5)` node array for `v`, slices split over `threads` (byte-identical at any count).
    fn nodes<S: Copy + Sync, T: Node + Send>(
        &self,
        v: &[S],
        dims: Dims,
        keep: usize,
        perm: Option<Stream>,
        threads: usize,
        conv: fn(S) -> T,
    ) -> Result<Array<'static>> {
        let slices: Vec<usize> = (0..dims.d).collect();
        let runs: Vec<Result<Vec<T>>> = map_runs(&slices, threads, |run| {
            encode_run(v, dims, self.normalize_coords, keep, perm, run, conv)
        });
        let mut out = Vec::with_capacity(dims.d * keep * NODE);
        for run in runs {
            out.extend(run?);
        }
        Array::owned(&[dims.d, keep, NODE], out)
    }
}

impl Stage for GraphEncoding {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !s.contains("kspace") {
            return Ok(());
        }
        let max_nodes = usize::try_from(self.max_nodes).ok().filter(|&m| m >= 1);
        let Some(max_nodes) = max_nodes else {
            return Err(Error::Value(format!(
                "graph_encoding: max_nodes must be >= 1, got {}",
                self.max_nodes
            )));
        };
        if self.k_neighbors < 1 {
            return Err(Error::Value(format!(
                "graph_encoding: k_neighbors must be >= 1, got {}",
                self.k_neighbors
            )));
        }
        let img = s.image("kspace")?;
        let [c, h, w, d] = img.shape();
        let dims = Dims { c, h, w, d };
        if dims.c == 0 {
            return Err(Error::Value(
                "graph_encoding: kspace has no channels (C == 0)".into(),
            ));
        }
        let n = dims.h * dims.w;
        let keep = n.min(max_nodes);
        let perm = if max_nodes < n {
            // The owner's file_id refusal comes first, then the draw scope.
            let st = StageCtx::per_sample_stream(s, "graph_encoding", self.run_seed, None)?;
            ctx.open("graph_encoding")?;
            Some(st)
        } else {
            None
        };
        let (t, dt) = (ctx.threads, img.data().dtype());
        let nodes = match dt {
            DType::F32 => self.nodes(img.data().view::<f32>()?, dims, keep, perm, t, |x| x)?,
            DType::F64 => self.nodes(img.data().view::<f64>()?, dims, keep, perm, t, |x| x)?,
            DType::C64 => {
                let v = img.data().view::<Complex<f32>>()?;
                self.nodes(v, dims, keep, perm, t, |x| x)?
            }
            DType::C128 => {
                let v = img.data().view::<Complex<f64>>()?;
                self.nodes(v, dims, keep, perm, t, |x| x)?
            }
            DType::I8 => self.nodes(img.data().view::<i8>()?, dims, keep, perm, t, |x| x as f32)?,
            DType::U8 => self.nodes(img.data().view::<u8>()?, dims, keep, perm, t, |x| x as f32)?,
            DType::I16 => {
                self.nodes(img.data().view::<i16>()?, dims, keep, perm, t, |x| x as f32)?
            }
            DType::U16 => {
                self.nodes(img.data().view::<u16>()?, dims, keep, perm, t, |x| x as f32)?
            }
            DType::I32 => {
                self.nodes(img.data().view::<i32>()?, dims, keep, perm, t, |x| x as f32)?
            }
            DType::U32 => {
                self.nodes(img.data().view::<u32>()?, dims, keep, perm, t, |x| x as f32)?
            }
            DType::I64 => {
                self.nodes(img.data().view::<i64>()?, dims, keep, perm, t, |x| x as f32)?
            }
            DType::U64 => {
                self.nodes(img.data().view::<u64>()?, dims, keep, perm, t, |x| x as f32)?
            }
            dt => {
                return Err(Error::Type(format!(
                    "graph_encoding: torch.{} kspace is not ported (the owner's promotion is float32 here)",
                    dt.name()
                )));
            }
        };
        s.insert_array("graph_nodes", nodes, false);
        s.insert(
            "graph_k_neighbors".into(),
            Entry::Meta(Meta::Int(self.k_neighbors)),
        );
        s.insert("graph_h".into(), Entry::Meta(Meta::Int(dims.h as i64)));
        s.insert("graph_w".into(), Entry::Meta(Meta::Int(dims.w as i64)));
        Ok(())
    }
}
