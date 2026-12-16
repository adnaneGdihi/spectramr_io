//! `.pt` as `torch.save(payload, path)` writes it (torch 2.14, `_use_new_zipfile_serialization`):
//! records `<name>/data.pkl`, `.format_version`, `.storage_alignment`, `byteorder`, `data/<n>` (one
//! per tensor, in payload order), `version` and `.data/serialization_id`, where `<name>` is the
//! file's stem. The payload is a dict; its leaves are numbers, strings, `None` and tensors.
//!
//! Differences from torch: each tensor owns its storage (views that share one are written twice);
//! a non-contiguous tensor is written C-contiguous, as `torch.save` would after `.contiguous()`;
//! the serialization id is a digest of the record CRCs and the length, not torch's; zip limits are
//! `pt_zip`'s. `torch.load(weights_only=True)` of the output equals the payload bitwise.
//!
//! Peak memory: the pickle + one gather chunk (`publish::BUF`) for a strided tensor, none for a
//! contiguous one. The file is published atomically (`publish`).

use super::dtype::DType;
use super::error::{Error, Result};
use super::pt_dump::{self, Node, Shape};
use super::pt_zip::Zip;
use super::publish::{BUF, publish, put, write_err};
use super::strided::View;
use std::io::Write;
use std::path::Path;

/// One tensor of the payload: its bytes as a (possibly strided) view of `dtype` elements.
pub struct TensorRef<'a> {
    pub view: &'a View<'a>,
    pub dtype: DType,
}

/// What a write produced.
#[derive(Debug)]
pub struct Stamp {
    pub archive: String,
    pub bytes: u64,
    pub tensors: usize,
}

/// torch's archive folder name: the file name up to its last `.`.
pub fn archive_name(path: &Path) -> String {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.rfind('.').map_or(name, |i| &name[..i]);
    if stem.is_empty() { "archive" } else { stem }.to_owned()
}

/// Refusals made before the first byte: the root is a dict, every tensor's view matches its dtype.
pub fn check(root: &Node, tensors: &[TensorRef]) -> Result<()> {
    if !matches!(root, Node::Dict(_)) {
        return Err(Error::Type(
            "write_pt takes a dict payload (the top level of a torch.save'd store)".into(),
        ));
    }
    for (i, t) in tensors.iter().enumerate() {
        if t.view.item() != t.dtype.size() {
            return Err(Error::Value(format!(
                "tensor {i}: {} elements are {} bytes, the view's are {}",
                t.dtype.name(),
                t.dtype.size(),
                t.view.item()
            )));
        }
    }
    Ok(())
}

fn text<W: Write>(z: &mut Zip<W>, name: &str, rec: &str, body: &[u8]) -> Result<()> {
    z.record(&format!("{name}/{rec}"), body.len() as u64, |o| {
        put(o, body, rec)
    })
}

pub fn write(path: &Path, root: &Node, tensors: &[TensorRef]) -> Result<Stamp> {
    check(root, tensors)?;
    let name = archive_name(path);
    let shapes: Vec<Shape> = tensors
        .iter()
        .map(|t| Shape {
            dtype: t.dtype,
            shape: t.view.shape(),
        })
        .collect();
    let pickle = pt_dump::dump(root, &shapes)?;
    let mut stamp = Stamp {
        archive: name.clone(),
        bytes: 0,
        tensors: tensors.len(),
    };
    publish(path, |out| {
        let mut z = Zip::new(out);
        let text = |z: &mut Zip<_>, rec: &str, body: &[u8]| text(z, &name, rec, body);
        text(&mut z, "data.pkl", &pickle)?;
        text(&mut z, ".format_version", b"1")?;
        text(&mut z, ".storage_alignment", b"64")?;
        text(&mut z, "byteorder", b"little")?;
        for (i, t) in tensors.iter().enumerate() {
            let size = (t.view.len() * t.view.item()) as u64;
            z.record(&format!("{name}/data/{i}"), size, |o| {
                match t.view.as_c_bytes() {
                    Some(bytes) => put(o, bytes, "a tensor"),
                    None => t.view.stream(o, BUF, |_| ()).map_err(write_err("a tensor")),
                }
            })?;
        }
        text(&mut z, "version", b"3\n")?;
        let mut crc = flate2::Crc::new();
        z.crcs().for_each(|c| crc.update(&c.to_le_bytes()));
        let id = format!("{:020}{:020}", crc.sum(), z.position());
        text(&mut z, ".data/serialization_id", id.as_bytes())?;
        stamp.bytes = z.finish()?;
        Ok(())
    })?;
    Ok(stamp)
}
