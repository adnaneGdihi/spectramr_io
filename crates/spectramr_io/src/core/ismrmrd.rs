//! ISMRMRD v1 (HDF5) raw acquisitions as a `Reader`: the imaging acquisitions of
//! `/<group>/data` as one complex64 array `[acquisition, channel, sample]`.
//!
//! Standard (ismrmrd.h, ismrmrd-python 1.15 `hdf5.py`): each row holds `head`, `traj`
//! (vlen float32, `number_of_samples × trajectory_dimensions`) and `data` (vlen float32,
//! `2 × number_of_samples × active_channels`, read as `(active_channels, number_of_samples)`
//! complex64). Flags are 1-based (`1 << (flag - 1)`). An acquisition is imaging unless it
//! carries one of the non-imaging flags below that the caller did not `include`;
//! PARALLEL_CALIBRATION (20) with PARALLEL_CALIBRATION_AND_IMAGING (21) is imaging. Samples are
//! cropped by `discard_pre` / `discard_post`, so k0 sits at `center_sample - discard_pre`
//! (attr `k0_sample`). Readouts flagged ACQ_IS_REVERSE (22) are returned as stored; reversing
//! them is the caller's choice (attr `is_reverse`).
//!
//! The kept acquisitions must be rectangular: one channel mask (popcount = active_channels),
//! one cropped sample count, one trajectory width, one encoding space. Otherwise
//! `Unsupported("ragged ismrmrd acquisitions ...")`; nothing is padded or dropped.
//! ACQ_COMPRESSION1-4 (53-56) on a kept line raise `Unsupported`. Waveforms are not read.
//!
//! Peak memory: `out + N_rows × record + 2 × traj_out + 2 × threads × largest heap collection
//! touched`, where `record` is the table row (372 B from ismrmrd-python), `out = 8 × acq × channel ×
//! sample` of the selection and `traj_out = 4 × acq × sample × td` (read by `attrs` into the attr
//! bytes, and the numpy copy). The table is bounded by what the file stores, before it is allocated
//! (`ismrmrd_bound.rs`): every chunk covering the declared rows must be stored, every index entry
//! must lie in the file, and a filtered table may be at most 1032 times their stored bytes; an
//! unfiltered one at most the file length.
//! Measured: out + ~2 MiB for a 31 and a 77.5 MiB read (native/profile/ismrmrd_read.py, td = 0;
//! the trajectory term is unmeasured). Payload collections are dropped with the call; the xml is
//! read through hdf5-reader, whose per-handle heap cache keeps its collection. Cost: the whole
//! head table is parsed on every call, even for one acquisition.
//! `read_into` splits the acquisitions over threads; each writes its own window of the output, so
//! the result does not depend on the count.
//!
//! Equivalence: bitwise against ismrmrd-python and a numpy flag filter
//! (native/tests/test_ismrmrd.py). Differences from ismrmrd-python, each pinned there: a mask that
//! disagrees with active_channels raises (`test_a_mask_that_disagrees_with_active_channels_raises`);
//! an all-zero mask reads as all active channels
//! (`test_zero_mask_from_ismrmrd_python_reads_as_all_active_channels`); rows are filtered and
//! cropped, where ismrmrd-python returns them uncropped
//! (`test_python_reader_keeps_noise_and_calibration_lines`).

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5::{self, Open};
use super::ismrmrd_bound;
use super::ismrmrd_flags::{check, exclusion, fill_unset_mask, is_kept, ragged};
use super::ismrmrd_head::{Acq, Table};
use super::ismrmrd_heap::Heap;
use super::limits::try_zeroed;
use super::reader::{Attrs, Layout, Order, Reader};
use super::scoped_par;
use super::select::{Dim, Selector, gather, out_shape, resolve};
use std::path::Path;
use std::sync::Arc;

pub struct Ismrmrd {
    pub(super) open: Arc<Open>,
    pub(super) group: String,
    pub(super) include: Vec<String>,
    pub(super) xml: String,
    pub(super) has_waveforms: bool,
    pub(super) kept: Vec<Acq>,
    pub(super) dims: Vec<Dim>,
    pub(super) shape: Vec<usize>,
    /// (channels, cropped samples, trajectory width).
    pub(super) geom: (usize, usize, usize),
    pub(super) file_len: u64,
}

fn group_of(open: &Open, key: Option<&str>, path: &str) -> Result<String> {
    if let Some(k) = key {
        return Ok(k.trim_matches('/').to_string());
    }
    let root = open.h5().root_group().map_err(hdf5::fmt_err)?;
    let (groups, _) = root.member_names().map_err(hdf5::fmt_err)?;
    let mut found = Vec::new();
    for g in groups {
        let sub = root.group(&g).map_err(hdf5::fmt_err)?;
        let (_, ds) = sub.member_names().map_err(hdf5::fmt_err)?;
        if ds.iter().any(|d| d == "data") && ds.iter().any(|d| d == "xml") {
            found.push(g);
        }
    }
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(Error::Value(format!(
            "{path}: no ISMRMRD group (a group holding 'data' and 'xml')"
        ))),
        many => Err(Error::Value(format!(
            "{path} holds ISMRMRD groups {many:?}; name one with group=..."
        ))),
    }
}

impl Ismrmrd {
    /// The selection of group `sel.key` (the file's only ISMRMRD group when `None`), keeping
    /// the non-imaging categories named in `include` as well.
    pub fn open_with(path: &Path, sel: &Selector, include: &[String]) -> Result<Self> {
        let excluded = exclusion(include)?;
        let p = path
            .to_str()
            .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
        let open = hdf5::open(p)?;
        let h5 = open.h5();
        let file_len = open.file.metadata()?.len();
        let group = group_of(&open, sel.key.as_deref(), p)?;
        let member = |m: &str| {
            h5.dataset(&format!("{group}/{m}")).map_err(|e| {
                Error::Value(format!(
                    "{p}: ISMRMRD group '{group}' has no readable '{m}': {e}"
                ))
            })
        };
        let ds = member("data")?;
        let xml = member("xml")?
            .read_strings()
            .map_err(|e| Error::Value(format!("{p}: ISMRMRD xml: {e}")))?
            .into_iter()
            .next()
            .ok_or_else(|| Error::Value(format!("{p}: ISMRMRD xml is empty")))?;
        let has_waveforms = h5.dataset(&format!("{group}/waveforms")).is_ok();
        let sb = h5.superblock();
        let table = Table::new(ds.dtype(), sb.offset_size)?;
        let header = h5
            .get_or_parse_header(ds.address())
            .map_err(hdf5::fmt_err)?;
        let (layout, filters, _) = hdf5::storage(&group, &header.messages, table.rec)?;
        let rows = ds.num_elements().map_err(hdf5::fmt_err)?;
        let need = ismrmrd_bound::table_bytes(
            &open,
            layout,
            !filters.is_empty(),
            (rows, table.rec as u64),
            file_len,
            p,
        )?;
        // A deflated table may claim up to the bound; its pages are committed only as rows land.
        let mut raw = try_zeroed(need as usize, "acquisition headers").map_err(|_| {
            Error::Io(format!(
                "{p}: cannot allocate {need} bytes for {rows} acquisition headers"
            ))
        })?;
        ds.read_raw_bytes_into(&mut raw).map_err(hdf5::fmt_err)?;
        let mut kept = Vec::new();
        for (row, rec) in raw.chunks_exact(table.rec).enumerate() {
            let mut a = table.decode(row, rec)?;
            fill_unset_mask(&mut a);
            if is_kept(a.flags, excluded) {
                check(&a, p)?;
                kept.push(a);
            }
        }
        drop(raw);
        if kept.is_empty() {
            return Err(Error::Value(format!(
                "{p}: none of {rows} acquisitions is kept (imaging plus include={include:?})"
            )));
        }
        let (nc, ns, td, _) = ragged(&kept)?;
        // Every kept payload lies in the file, so the output it sizes is bounded by the file.
        let stored = kept.iter().try_fold(0u64, |s, a| {
            s.checked_add(4 * (u64::from(a.data.count) + u64::from(a.traj.count)))
        });
        if stored.is_none_or(|s| s > file_len) {
            return Err(Error::Io(format!(
                "{p}: corrupt ISMRMRD file: acquisitions declare {stored:?} payload bytes; the file has {file_len}"
            )));
        }
        let dims = resolve(&sel.items, &[kept.len(), nc, ns])?;
        let shape = out_shape(&dims);
        Ok(Ismrmrd {
            open: open.clone(),
            group,
            include: include.to_vec(),
            xml,
            has_waveforms,
            kept,
            dims,
            shape,
            geom: (nc, ns, td),
            file_len,
        })
    }

    pub(super) fn heap(&self) -> Heap<'_> {
        let sb = self.open.h5().superblock();
        Heap::new(
            &self.open.file,
            self.file_len,
            sb.base_address,
            sb.offset_size,
            sb.length_size,
        )
    }

    pub(super) fn selected(&self) -> impl Iterator<Item = &Acq> {
        self.dims[0].indices().map(|i| &self.kept[i])
    }
}

impl Reader for Ismrmrd {
    const FORMAT: &'static str = "ismrmrd";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        Self::open_with(path, sel, &[])
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: self.shape.clone(),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        super::ismrmrd_attrs::attrs(self)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        if !cfg!(target_endian = "little") {
            return Err(Error::Unsupported("big-endian host".into()));
        }
        let (nc, _, _) = self.geom;
        let (cd, sd) = (self.dims[1], self.dims[2]);
        let per = cd.count * sd.count * 8;
        if out.len() != per * self.dims[0].count {
            return Err(Error::Value("output buffer has the wrong size".into()));
        }
        let picked: Vec<&Acq> = self.selected().collect();
        let threads = scoped_par::threads_for_bytes(out.len())?;
        let heap = self.heap();
        scoped_par::try_for_each_run(out, per, threads, |first, run| -> Result<()> {
            let mut heap = heap.fresh();
            for (a, dst) in picked[first..].iter().zip(run.chunks_exact_mut(per.max(1))) {
                let full = [nc, usize::from(a.ns)];
                let raw = heap.object(&a.data, full[0] * full[1] * 8)?;
                let (src, _) = raw.as_chunks::<8>();
                let (dst, _) = dst.as_chunks_mut::<8>();
                let shifted = Dim {
                    start: sd.start + usize::from(a.pre),
                    ..sd
                };
                gather(src, &full, &[cd, shifted], dst);
            }
            Ok(())
        })
    }
}
