//! Philips exported raw data (`.list` + `.data`) as a `Reader`: the vectors of one type as
//! complex64 `[line, channel, sample]`, as the TWIX and ISMRMRD readers return theirs.
//!
//! The path names either file or their common stem. The selector key is the vector type: `STD`
//! (imaging and spectroscopy data) when none is given, else for instance `NOI` (noise), `PHX` or
//! `NAV`; `attrs["vectors"]` counts what the file has. The samples are little-endian float32 pairs
//! at the offsets the `.list` file gives, returned as stored in list order: lines measured with a negative
//! read gradient (`is_reverse`) are not reversed and k-space is not sorted.
//!
//! Peak memory: the output (at most the size of the `.data` file), the index (`philips_list.rs`) and one batch per thread. Every vector is checked
//! against the file before anything is allocated. Not verified on a scanner's own export. The packed `.raw`/`.lab`
//! pair is not read: only a reverse-engineered, partial description of it is public.

use super::dtype::DType;
use super::error::{Error, Result};
use super::philips_list::{self, Index, LABELS};
use super::raw_vectors::{self, Stored};
use super::reader::{Attr, Attrs, Layout, Order, Reader};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct Philips {
    data: File,
    index: Index,
    kind: String,
    stored: Stored,
    dims: [Dim; 3],
    shape: Vec<usize>,
}

/// ISMRMRD's name of each entry of `LABELS` that has one.
const NAMES: [Option<&str>; LABELS.len()] = [
    None,
    Some("repetition"),
    Some("phase"),
    Some("contrast"),
    Some("slice"),
    None,
    None,
    None,
    None,
    None,
    Some("average"),
    None,
    None,
    None,
    None,
    None,
    None,
];
const KY: usize = 8;
const KZ: usize = 9;
const SIGN: usize = 11;

/// `(list, data)` of the pair `path` names, the case of its suffix kept.
fn pair(path: &Path) -> Result<(PathBuf, PathBuf)> {
    let suffix = path
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(match suffix.to_ascii_lowercase().as_str() {
        "list" | "data" if suffix.chars().all(char::is_uppercase) => {
            (path.with_extension("LIST"), path.with_extension("DATA"))
        }
        "list" | "data" => (path.with_extension("list"), path.with_extension("data")),
        "raw" | "lab" | "sin" => {
            return Err(Error::Unsupported(format!(
                ".{suffix} files: export .list/.data on the scanner, or convert the scan to ISMRMRD"
            )));
        }
        _ => {
            let with = |s: &str| {
                let mut p = path.as_os_str().to_owned();
                p.push(s);
                PathBuf::from(p)
            };
            (with(".list"), with(".data"))
        }
    })
}

impl Reader for Philips {
    const FORMAT: &'static str = "philips";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let (list, data) = pair(path)?;
        let kind = sel.key.clone().unwrap_or_else(|| "STD".into());
        let index = philips_list::read(staged::open(&list)?, &kind)?;
        let data = staged::open(&data)?;
        let len = data.metadata()?.len();
        if index.bytes == 0 || !index.bytes.is_multiple_of(8) {
            return Err(Error::Value(format!(
                "{kind} vectors of {} bytes hold no whole complex samples",
                index.bytes
            )));
        }
        // Rows may point at the same bytes, so the output is bounded by their sum as well.
        let need = index.bytes.checked_mul(index.offsets.len() as u64);
        if need.is_none_or(|n| n > len) {
            return Err(Error::Value(format!(
                "the .list file declares {} {kind} vectors of {} bytes; the .data file has {len} bytes",
                index.offsets.len(),
                index.bytes
            )));
        }
        let outside = |o: &&u64| o.checked_add(index.bytes).is_none_or(|e| e > len);
        if let Some(o) = index.offsets.iter().find(outside) {
            return Err(Error::Value(format!(
                "a {kind} vector at byte {o} runs past the .data file of {len} bytes"
            )));
        }
        let stored = Stored {
            dtype: DType::F32,
            big_endian: false,
            samples: (index.bytes / 8) as usize,
        };
        let dims = resolve(
            &sel.items,
            &[index.labels.len(), index.channels.len(), stored.samples],
        )?;
        let shape = out_shape(&dims);
        let dims = dims
            .try_into()
            .map_err(|_| Error::Value("a raw selection has three axes".into()))?;
        Ok(Philips {
            data,
            index,
            kind,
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
        let i = &self.index;
        let n = self.dims[0].count;
        let lines = || self.dims[0].indices().map(|l| &i.labels[l]);
        let column = |k: usize| -> Attr {
            if !i.present[k] {
                return Attr::None;
            }
            let b = lines().flat_map(|r| r[k].to_ne_bytes()).collect();
            Attr::Array(DType::I32, vec![n], b)
        };
        let smallest = |k: usize| i.labels.iter().map(|r| r[k]).min().unwrap_or(0);
        // Counted from the smallest step of the file, as the ISMRMRD counters start at 0.
        let step = |k: usize| -> Attr {
            let min = i64::from(smallest(k));
            let from = |v: i32| (i64::from(v) - min) as u32;
            let b = lines().flat_map(|r| from(r[k]).to_ne_bytes()).collect();
            Attr::Array(DType::U32, vec![n], b)
        };
        let reverse = lines().map(|r| u8::from(r[SIGN] < 0)).collect();
        let index = self.dims[0]
            .indices()
            .flat_map(|l| (l as i64).to_ne_bytes())
            .collect();
        let vectors = i.types.iter();
        let mut out: Attrs = vec![
            ("source_format".into(), "philips".into()),
            ("format".into(), "list/data".into()),
            ("vector_type".into(), self.kind.as_str().into()),
            ("samples".into(), Attr::Int(self.stored.samples as i64)),
            ("channels".into(), Attr::Int(i.channels.len() as i64)),
            ("n_kept".into(), Attr::Int(i.labels.len() as i64)),
            (
                "channel_ids".into(),
                Attr::List(i.channels.iter().map(|&c| Attr::Int(c.into())).collect()),
            ),
            (
                "vectors".into(),
                Attr::Dict(
                    vectors
                        .map(|(t, n)| (t.clone(), Attr::Int(*n as i64)))
                        .collect(),
                ),
            ),
            ("kspace_encode_step_1".into(), step(KY)),
            ("kspace_encode_step_2".into(), step(KZ)),
            (
                "kspace_center_step".into(),
                Attr::Tuple(
                    [KY, KZ]
                        .map(|k| Attr::Int(-i64::from(smallest(k))))
                        .to_vec(),
                ),
            ),
            (
                "is_reverse".into(),
                Attr::Array(DType::Bool, vec![n], reverse),
            ),
            (
                "imaging_line_index".into(),
                Attr::Array(DType::I64, vec![n], index),
            ),
        ];
        for (k, name) in LABELS.iter().enumerate() {
            out.push((NAMES[k].unwrap_or(name).into(), column(k)));
        }
        let general = i.info.iter().map(|e| {
            let index = e.index.iter().map(|&v| Attr::Int(v)).collect();
            Attr::Tuple(vec![
                e.name.as_str().into(),
                Attr::Tuple(index),
                e.value.as_str().into(),
            ])
        });
        out.push(("general_info".into(), Attr::List(general.collect())));
        for key in ["kx_range", "ky_range", "kz_range"] {
            out.push((key.into(), self.range(key)));
        }
        Ok(out)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let nc = self.index.channels.len();
        let offsets = &self.index.offsets;
        raw_vectors::read(
            &self.data,
            self.stored,
            self.dims,
            |l, c| offsets[l * nc + c],
            out,
        )
    }
}

impl Philips {
    /// `(first, last)` of the first general-information line named `key`.
    fn range(&self, key: &str) -> Attr {
        let found = self.index.info.iter().find(|e| e.name == key);
        let v: Option<Vec<Attr>> = found.and_then(|e| {
            let words = e.value.split_whitespace();
            words.map(|w| w.parse().ok().map(Attr::Int)).collect()
        });
        v.map_or(Attr::None, Attr::Tuple)
    }
}
