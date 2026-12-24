//! Read-only HDF5 for k-space files: `hdf5-reader` (pure Rust) parses the metadata, and
//! `hdf5_data` reads the raw data straight into the caller's buffer. Element types are the
//! little-endian numerics, h5py's bool enum and h5py's `{r, i}` complex compounds; filters are
//! deflate and shuffle. Anything else raises instead of being read approximately.

use super::hdf5_index;
pub use super::hdf5_open::{close_all, max_open, open, open_count, open_probe};
pub use super::hdf5_types::{DType, elem_of, elem_of_named};
use super::read_cache::FileId;
use hdf5_reader::chunk_index::ChunkEntry;
use hdf5_reader::error::Error as H5Error;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::fill_value::FillTime;
use hdf5_reader::messages::layout::DataLayout;
use hdf5_reader::{Attribute, Hdf5File};
use std::collections::HashMap;
use std::fs::File;
use std::sync::{Arc, Mutex, OnceLock};

pub use super::error::{Error, Result};

pub fn fmt_err(e: impl std::fmt::Display) -> Error {
    Error::Io(e.to_string())
}

pub enum Layout {
    Compact(Vec<u8>),
    /// File offset of the data (`None` when never written) and its stored byte length.
    Contiguous(Option<u64>, u64),
    Chunked {
        dims: Vec<u64>,
        entries: HashMap<Vec<u64>, ChunkEntry>,
    },
}

/// Everything a read needs, parsed once per open file and dataset.
pub struct Plan {
    pub name: String,
    pub shape: Vec<u64>,
    pub elem: DType,
    pub layout: Layout,
    /// (filter id, client data) in the order they were applied on write.
    pub filters: Vec<(u16, Vec<u32>)>,
    /// What unwritten storage reads as; `None` under `fill_time=never`, where libhdf5 leaves
    /// the caller's buffer untouched, so there is no value to return.
    pub fill: Option<Vec<u8>>,
    pub attrs: Vec<Attribute>,
}

pub struct Open {
    pub file: Arc<File>,
    /// The identity of `file` when it was opened; decoded chunks are cached under it.
    pub id: FileId,
    /// Whether `file` is a node-local copy (`staged`); `id` is then the source's.
    pub staged: bool,
    h5: Hdf5File,
    plans: Mutex<HashMap<String, Arc<Plan>>>,
    root_attrs: OnceLock<Vec<Attribute>>,
}

impl Open {
    pub fn new(file: Arc<File>, h5: Hdf5File, id: FileId, staged: bool) -> Self {
        Open {
            file,
            id,
            staged,
            h5,
            plans: Mutex::new(HashMap::new()),
            root_attrs: OnceLock::new(),
        }
    }
}

pub(super) fn dataset_names(h5: &Hdf5File) -> Result<Vec<String>> {
    let mut names = Vec::new();
    let mut stack = vec![(String::new(), h5.root_group().map_err(fmt_err)?)];
    while let Some((prefix, group)) = stack.pop() {
        let (groups, datasets) = group.member_names().map_err(fmt_err)?;
        names.extend(datasets.iter().map(|d| format!("{prefix}{d}")));
        for g in groups {
            stack.push((format!("{prefix}{g}/"), group.group(&g).map_err(fmt_err)?));
        }
    }
    names.sort();
    Ok(names)
}

fn root(e: &H5Error) -> &H5Error {
    match e {
        H5Error::Context { source, .. } => root(source),
        e => e,
    }
}

pub(super) fn not_found(e: &H5Error) -> bool {
    matches!(
        root(e),
        H5Error::DatasetNotFound(_) | H5Error::GroupNotFound(_)
    )
}

/// A file feature the library declines (a virtual dataset is layout class 3), not corruption.
fn unsupported(e: &H5Error) -> bool {
    matches!(
        root(e),
        H5Error::UnsupportedLayoutClass(_)
            | H5Error::UnsupportedDatatypeClass(_)
            | H5Error::UnsupportedFilter(_)
            | H5Error::UnsupportedEncoding(_)
    )
}

/// Message types with no bearing on a dataset's values: Bogus (0x09), Driver Info (0x14) and
/// File Space Info (0x17). Every other type the library does not parse raises.
const INERT_UNKNOWN: [u16; 3] = [0x09, 0x14, 0x17];

/// A dataset's layout message, filter pipeline and fill value.
pub type Storage = (Option<DataLayout>, Vec<(u16, Vec<u32>)>, Option<Vec<u8>>);

/// `(layout, filters, fill)` from a dataset's header messages. A message that moves or
/// transforms the stored values and is not implemented here raises, so the dataset is never
/// read as its fill value or as still-filtered bytes.
pub fn storage(name: &str, messages: &[HdfMessage], elem_size: usize) -> Result<Storage> {
    let (mut layout, mut filters, mut fill) = (None, Vec::new(), Some(vec![0u8; elem_size]));
    let mut never = false;
    for m in messages {
        match m {
            HdfMessage::DataLayout(l) => layout = Some(l.layout.clone()),
            HdfMessage::FilterPipeline(p) => {
                filters = p
                    .filters
                    .iter()
                    .map(|f| (f.id, f.client_data.clone()))
                    .collect()
            }
            HdfMessage::FillValue(f) => {
                // The format stores 0 = on allocation, 1 = never, 2 = if set; hdf5-reader 0.13
                // names value 1 `Always`. `native/tests/test_hdf5.py` pins this with an h5py
                // file. A file can carry both fill messages and only the new one records the
                // time, so the flag must survive the other message.
                never |= matches!(f.fill_time, FillTime::Always);
                if let Some(v) = f.value.as_ref().filter(|v| v.len() == elem_size) {
                    fill = Some(v.clone());
                }
            }
            HdfMessage::ExternalFiles(_) => {
                return Err(Error::Unsupported(format!(
                    "{name}: raw data stored in external files"
                )));
            }
            HdfMessage::Shared(s) => {
                return Err(Error::Unsupported(format!(
                    "{name}: shared header message that could not be resolved: {s:?}"
                )));
            }
            HdfMessage::Unknown { type_id, .. } if !INERT_UNKNOWN.contains(type_id) => {
                return Err(Error::Unsupported(format!(
                    "{name}: header message type {type_id:#06x} is not understood"
                )));
            }
            _ => {}
        }
    }
    Ok((layout, filters, fill.filter(|_| !never)))
}

impl Open {
    /// The parsed file, for readers of datasets `plan` refuses (ISMRMRD's vlen compound table).
    pub(super) fn h5(&self) -> &Hdf5File {
        &self.h5
    }

    /// The first string of dataset `name` (fixed or variable length), `None` when it is absent.
    pub fn string_dataset(&self, name: &str) -> Result<Option<String>> {
        match self.h5.dataset(name) {
            Ok(ds) => Ok(ds.read_strings().map_err(fmt_err)?.into_iter().next()),
            Err(e) if not_found(&e) => Ok(None),
            Err(e) => Err(fmt_err(e)),
        }
    }

    /// The root group's attributes (fastMRI keeps `acquisition`, `max`, `norm` there).
    pub fn file_attrs(&self) -> Result<Vec<Attribute>> {
        if let Some(a) = self.root_attrs.get() {
            return Ok(a.clone());
        }
        let a = self
            .h5
            .root_group()
            .and_then(|g| g.attributes())
            .map_err(fmt_err)?;
        Ok(self.root_attrs.get_or_init(|| a).clone())
    }

    /// The plan for `key`, or for the file's only dataset when `key` is `None` (as `readers/hdf5.py`).
    pub fn plan(&self, path: &str, key: Option<&str>) -> Result<Arc<Plan>> {
        self.plan_named(path, key, ("r", "i"))
    }

    /// [`Open::plan`] with the complex compound's field names given (`elem_of_named`).
    pub fn plan_named(
        &self,
        path: &str,
        key: Option<&str>,
        complex: (&str, &str),
    ) -> Result<Arc<Plan>> {
        let name_key = key.unwrap_or("").trim_start_matches('/');
        let wanted = format!("{name_key}\0{}\0{}", complex.0, complex.1);
        if let Some(p) = self.plans.lock().map_err(fmt_err)?.get(&wanted) {
            return Ok(p.clone());
        }
        let name = match key {
            Some(_) => name_key.to_string(),
            None => match dataset_names(&self.h5)?.as_slice() {
                [only] => only.clone(),
                names => {
                    return Err(Error::Value(format!(
                        "{path} holds datasets {names:?}; name one with Selector(key=...)"
                    )));
                }
            },
        };
        let plan = Arc::new(self.build(path, &name, complex)?);
        self.plans
            .lock()
            .map_err(fmt_err)?
            .insert(wanted, plan.clone());
        Ok(plan)
    }

    fn build(&self, path: &str, name: &str, complex: (&str, &str)) -> Result<Plan> {
        let ds = self.h5.dataset(name).map_err(|e| {
            let names = dataset_names(&self.h5).unwrap_or_default();
            let msg = format!("{path}: dataset '{name}' cannot be opened: {e}");
            if names.iter().any(|n| n == name) || unsupported(&e) {
                return Error::Unsupported(msg);
            }
            if !not_found(&e) {
                return Error::Io(msg);
            }
            Error::Key(format!(
                "{path} has no dataset '{name}'; datasets: {names:?}"
            ))
        })?;
        let elem = elem_of_named(ds.dtype(), complex)?;
        let header = self.h5.get_or_parse_header(ds.address()).map_err(fmt_err)?;
        let sb = self.h5.superblock();
        let (layout, filters, fill) = storage(name, &header.messages, elem.size())?;
        let shape = ds.shape().to_vec();
        // As libhdf5: a dimension above its stored maximum is a corrupt dataspace.
        let max = ds.max_dims().filter(|m| m.len() == shape.len());
        if let Some(k) =
            max.and_then(|m| (0..shape.len()).find(|&k| m[k] != u64::MAX && shape[k] > m[k]))
        {
            return Err(Error::Io(format!(
                "{name}: dataspace dim {k} size {} exceeds its maximum",
                shape[k]
            )));
        }
        let undefined = |a: u64| a == u64::MAX >> (64 - 8 * u32::from(sb.offset_size));
        let layout = match layout.ok_or_else(|| Error::Io(format!("{name}: no layout message")))? {
            DataLayout::Compact { data } => Layout::Compact(data),
            DataLayout::Contiguous { address, size } => Layout::Contiguous(
                (!undefined(address)).then_some(sb.base_address.saturating_add(address)),
                size,
            ),
            DataLayout::Chunked {
                address,
                dims,
                chunk_indexing,
                ..
            } => {
                let ndim = shape.len();
                // Layout v4 keeps the element size as a trailing chunk dimension.
                let trailing = dims.len() == ndim + 1 && dims[ndim] as usize == elem.size();
                let cdims = dims[..if trailing { ndim } else { dims.len() }].to_vec();
                if ndim == 0 {
                    // As libhdf5: a scalar dataspace cannot be chunked.
                    return Err(Error::Io(format!(
                        "{name}: chunked layout on a scalar dataspace"
                    )));
                }
                if cdims.len() != ndim || cdims.contains(&0) {
                    return Err(Error::Io(format!(
                        "{name}: chunk dims {dims:?} do not fit shape {shape:?}"
                    )));
                }
                let found = if undefined(address) {
                    Vec::new()
                } else {
                    hdf5_index::chunk_entries(
                        &self.h5,
                        address,
                        &shape,
                        &cdims,
                        elem.size(),
                        !filters.is_empty(),
                        (chunk_indexing.as_ref(), ds.max_dims()),
                    )?
                };
                let mut entries = HashMap::with_capacity(found.len());
                for mut e in found {
                    e.offsets.truncate(ndim);
                    e.address = e.address.saturating_add(sb.base_address);
                    // As libhdf5: a key off the chunk grid is corrupt; one past the extent is stale.
                    if e.offsets
                        .iter()
                        .zip(&cdims)
                        .any(|(&o, &c)| o % u64::from(c) != 0)
                    {
                        return Err(Error::Io(format!(
                            "{name}: bad chunk coordinate {:?}",
                            e.offsets
                        )));
                    }
                    if e.offsets.iter().zip(&shape).any(|(&o, &n)| o >= n) {
                        continue;
                    }
                    if let Some(dup) = entries.insert(e.offsets.clone(), e) {
                        return Err(Error::Io(format!(
                            "{name}: chunk {:?} indexed twice",
                            dup.offsets
                        )));
                    }
                }
                Layout::Chunked {
                    dims: cdims.iter().map(|&d| u64::from(d)).collect(),
                    entries,
                }
            }
        };
        Ok(Plan {
            name: format!("/{name}"),
            shape,
            elem,
            layout,
            filters,
            fill,
            attrs: ds.attributes(),
        })
    }
}
