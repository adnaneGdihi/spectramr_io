//! GE raw data in a P-file (`P12345.7`) as a `Reader`: its frames as complex64
//! `[line, channel, sample]`, as the TWIX and ISMRMRD readers return theirs.
//!
//! Only the header revisions of `ge_header.rs` are read; the data start at the offset the header
//! gives. A receiver holds its slices, a slice its echoes, and an echo a baseline frame followed by the
//! phase-encoding frames; a frame is interleaved (real, imaginary) int16 or int32 numbers. That
//! order is the one of toppe's `loadpfile.m` (MIT). The baseline frames are left out. The file size must be exactly what the header
//! implies, so a header read at wrong offsets raises instead of returning noise.
//!
//! Lines come slice by slice, echo by echo, frame by frame, as stored. A P-file does not say which
//! phase encoding a frame holds (the sequence decides), nor the field of view at a place published for every
//! revision, so `kspace_encode_step_1` is the frame number and the geometry is not reported.
//! ScanArchive files need GE's own library and are refused.
//!
//! Peak memory: the output (at most twice the file) and one batch per thread. Tested on files
//! written from the published layout only; no scanner file has been read.

use super::dtype::DType;
use super::error::{Error, Result};
use super::ge_header::{HEAD, Header, parse};
use super::raw_vectors::{self, Stored};
use super::reader::{Attr, Attrs, Layout, Order, Reader};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct Pfile {
    file: File,
    head: Header,
    stored: Stored,
    dims: [Dim; 3],
    shape: Vec<usize>,
}

impl Reader for Pfile {
    const FORMAT: &'static str = "ge";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        if let Some(k) = &sel.key {
            return Err(Error::Value(format!(
                "a P-file has no members, got key {k:?}"
            )));
        }
        let file = staged::open(path)?;
        let len = file.metadata()?.len();
        if len < HEAD as u64 {
            return Err(Error::Value(format!(
                "a file of {len} bytes is too short for a GE P-file"
            )));
        }
        let mut b = [0u8; HEAD];
        file.read_exact_at(&mut b, 0)?;
        if b.starts_with(b"\x89HDF") {
            return Err(Error::Unsupported(
                "GE ScanArchive (HDF5): convert it to ISMRMRD with GE's own tools".into(),
            ));
        }
        let head = parse(&b)?;
        let stored = Stored {
            dtype: if head.point_size == 2 {
                DType::I16
            } else {
                DType::I32
            },
            big_endian: false,
            samples: head.samples,
        };
        let need = [head.frames + 1, head.echoes, head.slices, head.channels]
            .iter()
            .try_fold((2 * head.point_size * head.samples) as u64, |n, &d| {
                n.checked_mul(d as u64)
            })
            .and_then(|n| n.checked_add(head.off_data));
        if need != Some(len) {
            return Err(Error::Value(format!(
                "the P-file has {len} bytes, but its header implies {need:?}: {} channels x {} slices \
                 x {} echoes x ({} + 1 baseline) frames x {} samples from byte {}",
                head.channels, head.slices, head.echoes, head.frames, head.samples, head.off_data
            )));
        }
        // The product fits: it is under the file size.
        let lines = head.slices * head.echoes * head.frames;
        let dims = resolve(&sel.items, &[lines, head.channels, head.samples])?;
        let shape = out_shape(&dims);
        let dims = dims
            .try_into()
            .map_err(|_| Error::Value("a raw selection has three axes".into()))?;
        Ok(Pfile {
            file,
            head,
            stored,
            dims,
            shape,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: self.shape.clone(),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let h = &self.head;
        let n = self.dims[0].count;
        let per_line = |f: &dyn Fn(usize) -> usize| {
            let b = self.dims[0]
                .indices()
                .flat_map(|l| (f(l) as u32).to_ne_bytes())
                .collect();
            Attr::Array(DType::U32, vec![n], b)
        };
        let ids = h.first_receiver..h.first_receiver + h.channels;
        let index = self.dims[0]
            .indices()
            .flat_map(|l| (l as i64).to_ne_bytes())
            .collect();
        let bandwidth = f64::from(h.spectral_width);
        let int = |v: usize| Attr::Int(v as i64);
        Ok(vec![
            ("source_format".into(), "ge".into()),
            (
                "software_version".into(),
                Attr::Str(format!("{:.3}", h.revision)),
            ),
            (
                "disk_dtype".into(),
                Attr::Dtype(self.stored.dtype.name().into()),
            ),
            ("samples".into(), int(h.samples)),
            ("channels".into(), int(h.channels)),
            ("n_kept".into(), int(h.slices * h.echoes * h.frames)),
            ("channel_ids".into(), Attr::List(ids.map(int).collect())),
            ("slices".into(), int(h.slices)),
            ("echoes".into(), int(h.echoes)),
            ("frames".into(), int(h.frames)),
            (
                "sample_time_us".into(),
                Attr::from((bandwidth > 0.0).then_some(1e6 / bandwidth)),
            ),
            ("line_order".into(), "acquisition".into()),
            ("kspace_encode_step_1".into(), per_line(&|l| l % h.frames)),
            ("contrast".into(), per_line(&|l| l / h.frames % h.echoes)),
            ("slice".into(), per_line(&|l| l / (h.frames * h.echoes))),
            (
                "imaging_line_index".into(),
                Attr::Array(DType::I64, vec![n], index),
            ),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let h = self.head;
        let frame = (2 * h.point_size * h.samples) as u64;
        let per_echo = h.frames as u64 + 1;
        let receiver = per_echo * (h.echoes * h.slices) as u64;
        let at = |line: usize, channel: usize| {
            let (echo, view) = ((line / h.frames) as u64, (line % h.frames) as u64);
            // Frame 0 of every echo is the baseline.
            h.off_data + (channel as u64 * receiver + echo * per_echo + view + 1) * frame
        };
        raw_vectors::read(&self.file, self.stored, self.dims, at, out)
    }
}
