//! A tensor of a `.pt` archive as a `Reader`: the entry is named by `sel.key` (a path, see
//! `pt_list`; empty for a bare tensor), the selection is NumPy basic indexing of its shape, and
//! the output is C-ordered and native-endian. float16 and bfloat16 come back as raw 16-bit words
//! (`attrs["torch_dtype"]` says which), so no value is converted.
//!
//! Peak memory: output + the parsed pickle (at most 64 MiB) + one of: the storage span of a strided
//! selection when that span is at most 64 MiB (read once, gathered from memory), or else one 64 KiB
//! window per strided run. A contiguous run is read in place into the output; outer dims that
//! continue it in storage are folded in, so a whole C-contiguous tensor is one read. A deflated
//! member is inflated whole (`npz::read_member`), so its peak is the storage size. Storage bytes are checked
//! against the declared size before any read. No threads: the reader is fork-safe by construction.
//!
//! Equivalence: bitwise against `torch.load(weights_only=True)` on the same file
//! (native/tests/test_pt.py). Differences, each stated there: values are returned as numpy-style
//! arrays in the caller's buffer (no tensor, no autograd state; `requires_grad` is reported);
//! float16/bfloat16 are raw bits; big-endian storages and legacy files raise `NotImplementedError`.

use super::convert::swap_in_place;
use super::error::{Error, Result};
use super::pt_archive::{self, Archive};
use super::pt_list;
use super::pt_source::{Source, span, to_i64};
use super::pt_value::{Elem, Tensor};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::{Ax, Dim, Selector, out_shape, resolve};
use std::path::Path;

const WINDOW: usize = 64 << 10;
/// A strided selection whose storage span fits here is read once and gathered from memory.
const SPAN_CAP: usize = 64 << 20;
/// A selection larger than the storage it views (zero or overlapping strides, as `expand()`
/// makes) is decoded up to this size; a kilobyte file could otherwise ask for any output.
const EXPANDED_CAP: u64 = 1 << 30;

/// The tensor's fields the reader needs, copied out of the tree (the `Reader` trait is `Send`).
pub struct PtTensor {
    pub(super) src: Source,
    pub(super) elem: Elem,
    pub(super) offset: usize,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<usize>,
    requires_grad: bool,
    pub(super) storage_key: String,
    pub(super) numel: u64,
    location: String,
    dims: Vec<Dim>,
    path: String,
}

impl PtTensor {
    /// The tensor `t` of `archive` under the selection `items`, its storage not yet opened.
    pub fn plan(archive: &Archive, t: &Tensor, key: String, items: &[Ax]) -> Result<Self> {
        let dims = resolve(items, &t.shape)?;
        let elem = t.elem;
        let out_bytes = dims.iter().try_fold(elem.dtype.size() as u64, |n, d| {
            n.checked_mul(d.count as u64)
        });
        if out_bytes.is_none_or(|n| n > t.storage.nbytes.max(EXPANDED_CAP)) {
            return Err(Error::Value(format!(
                "selection of {key:?} expands a {}-byte storage past {EXPANDED_CAP} bytes; \
                 select fewer elements of this expanded view",
                t.storage.nbytes
            )));
        }
        let member = archive.storage(&t.storage.key)?;
        if member.size < t.storage.nbytes {
            return Err(Error::Value(format!(
                "storage {} holds {} bytes; its declared size is {}",
                t.storage.key, member.size, t.storage.nbytes
            )));
        }
        Ok(PtTensor {
            src: Source::Pending(member.clone()),
            elem,
            offset: t.offset,
            shape: t.shape.clone(),
            strides: t.strides.clone(),
            requires_grad: t.requires_grad,
            storage_key: t.storage.key.to_string(),
            numel: t.storage.nbytes / elem.dtype.size() as u64,
            location: t.storage.location.to_string(),
            dims,
            path: key,
        })
    }

    /// Open the storage from the file at `path`.
    pub fn bind(mut self, path: &Path) -> Result<Self> {
        self.src = self.src.bind(path)?;
        Ok(self)
    }

    /// The selection's storage span, read once when the run is strided and the span is small.
    fn span_cache(&self, run_step: i64, esize: usize) -> Result<Option<(i64, Vec<u8>)>> {
        if run_step == 1 {
            return Ok(None);
        }
        let (lo, hi) = span(to_i64(self.offset)?, &self.dims, &self.strides)?;
        let bytes = usize::try_from((hi - lo + 1) as u64 * esize as u64).unwrap_or(usize::MAX);
        if bytes > SPAN_CAP || lo < 0 {
            return Ok(None);
        }
        let mut buf = vec![0u8; bytes];
        self.src.read(lo as u64 * esize as u64, &mut buf)?;
        Ok(Some((lo, buf)))
    }

    /// Element index of the run start: `offset + Σ at_k * stride_k`, with checked arithmetic.
    fn start(&self, pos: &[usize], run: Option<usize>) -> Result<i64> {
        let mut e = to_i64(self.offset)?;
        for (k, d) in self.dims.iter().enumerate() {
            let p = if run == Some(k) || k >= pos.len() {
                0
            } else {
                pos[k]
            };
            let term = to_i64(d.at(p))?
                .checked_mul(to_i64(self.strides[k])?)
                .ok_or_else(|| Error::Value("element index overflows".into()))?;
            e = e
                .checked_add(term)
                .ok_or_else(|| Error::Value("element index overflows".into()))?;
        }
        Ok(e)
    }

    /// `count` elements from element `off`, `step` apart, into `dst` (count * esize bytes). With
    /// `cache` (the storage span from element `base`), they are gathered from memory.
    fn run(
        &self,
        off: i64,
        step: i64,
        count: usize,
        dst: &mut [u8],
        cache: Option<&(i64, Vec<u8>)>,
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        let esize = self.elem.dtype.size();
        let numel = self.numel as i64;
        let inside = |e: i64| (0..numel).contains(&e);
        if let Some((base, buf)) = cache {
            for j in 0..count {
                let p = off + j as i64 * step - base;
                let at =
                    usize::try_from(p).map_err(|_| Error::Value("gather index".into()))? * esize;
                let src = buf
                    .get(at..at + esize)
                    .ok_or_else(|| Error::Value("gather past the span".into()))?;
                dst[j * esize..(j + 1) * esize].copy_from_slice(src);
            }
            return Ok(());
        }
        if step == 1 {
            if !inside(off) || !inside(off + count as i64 - 1) {
                return Err(Error::Value("selection reaches past the storage".into()));
            }
            return self.src.read(off as u64 * esize as u64, dst);
        }
        let mag = usize::try_from(step.unsigned_abs())
            .map_err(|_| Error::Value("stride overflows".into()))?;
        let per = ((WINDOW / esize) / mag.max(1)).max(1);
        if scratch.len() < WINDOW {
            scratch.resize(WINDOW, 0);
        }
        let mut i = 0;
        while i < count {
            let k = per.min(count - i);
            let first = off + i as i64 * step;
            let last = first + (k as i64 - 1) * step;
            let (lo, hi) = (first.min(last), first.max(last).saturating_add(1));
            if !inside(lo) || !inside(hi - 1) {
                return Err(Error::Value("selection reaches past the storage".into()));
            }
            let span = (hi - lo) as usize * esize;
            self.src
                .read(lo as u64 * esize as u64, &mut scratch[..span])?;
            for j in 0..k {
                let p = usize::try_from(first + j as i64 * step - lo)
                    .map_err(|_| Error::Value("gather index".into()))?
                    * esize;
                dst[(i + j) * esize..(i + j + 1) * esize].copy_from_slice(&scratch[p..p + esize]);
            }
            i += k;
        }
        Ok(())
    }
}

impl PtTensor {
    /// For raw float16/bfloat16 words, a sample's nonzero test on its bits (`-0.0` is zero, NaN is
    /// not); `None` for dtypes the generic test reads.
    pub fn word_nonzero(&self) -> Option<fn(&[u8]) -> bool> {
        matches!(self.elem.torch, "float16" | "bfloat16")
            .then_some(|e| u16::from_ne_bytes([e[0], e[1]]) & 0x7fff != 0)
    }
}

impl Reader for PtTensor {
    const FORMAT: &'static str = "pt";

    /// The tensor at `sel.key` of the archive at `path`.
    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let key = sel.key.clone().unwrap_or_default();
        let archive: Archive = pt_archive::open(path)?;
        let t = pt_list::resolve(&archive.root, &key)?;
        Self::plan(&archive, &t, key, &sel.items)?.bind(path)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.elem.dtype,
            shape: out_shape(&self.dims),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        Ok(vec![
            ("source_format".into(), "torch_pt".into()),
            ("key".into(), self.path.as_str().into()),
            ("torch_dtype".into(), self.elem.torch.into()),
            (
                "raw_bits".into(),
                matches!(self.elem.torch, "float16" | "bfloat16").into(),
            ),
            ("shape_on_disk".into(), shape_attr(&self.shape)),
            ("strides_on_disk".into(), shape_attr(&self.strides)),
            ("storage_offset".into(), Attr::Int(self.offset as i64)),
            ("storage_key".into(), self.storage_key.as_str().into()),
            ("storage_numel".into(), Attr::Int(self.numel as i64)),
            ("storage_location".into(), self.location.as_str().into()),
            ("requires_grad".into(), self.requires_grad.into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let esize = self.elem.dtype.size();
        if self.dims.iter().any(|d| d.count == 0) {
            return Ok(());
        }
        // The run is the innermost dim with more than one entry; the dims after it are single.
        let run = self.dims.iter().rposition(|d| d.count > 1);
        let mut outer = run.unwrap_or(0);
        let (mut run_count, run_step) = match run {
            Some(r) => {
                let step = i64::try_from(self.dims[r].step as i128 * self.strides[r] as i128)
                    .map_err(|_| Error::Value("stride overflows".into()))?;
                (self.dims[r].count, step)
            }
            None => (1, 0),
        };
        // An outer dim joins the run when its step lands where the run ends (a C-contiguous block).
        while run.is_some() && outer > 0 {
            let d = &self.dims[outer - 1];
            let step = d.step as i128 * self.strides[outer - 1] as i128;
            if d.count != 1 && step != run_step as i128 * run_count as i128 {
                break;
            }
            run_count *= d.count;
            outer -= 1;
        }
        let mut pos = vec![0usize; outer];
        let mut scratch = Vec::new();
        let cache = self.span_cache(run_step, esize)?;
        let mut at = 0usize;
        loop {
            let off = self.start(&pos, run)?;
            let bytes = run_count * esize;
            let dst = out
                .get_mut(at..at + bytes)
                .ok_or_else(|| Error::Value("output too small".into()))?;
            self.run(off, run_step, run_count, dst, cache.as_ref(), &mut scratch)?;
            at += bytes;
            let mut k = outer;
            let more = loop {
                if k == 0 {
                    break false;
                }
                k -= 1;
                pos[k] += 1;
                if pos[k] < self.dims[k].count {
                    break true;
                }
                pos[k] = 0;
            };
            if !more {
                break;
            }
        }
        if cfg!(target_endian = "big") && esize > 1 {
            swap_in_place(&mut out[..at], self.elem.dtype.swap_unit());
        }
        Ok(())
    }
}
