//! The `data.pkl` of a `.pt` archive, in the opcodes `torch.save` (torch 2.14, protocol 2) emits for
//! a dict of tensors and plain values: each tensor is `torch._utils._rebuild_tensor_v2` over a
//! persistent id `('storage', torch.<X>Storage, '<n>', 'cpu', numel)`, offset 0, its shape and
//! C-contiguous strides, `requires_grad` false and an empty `OrderedDict` of backward hooks
//! (uint16/32/64: `_rebuild_tensor_v3` over an `UntypedStorage` counted in bytes, as torch does).
//! Globals are memoised as the pickler does; other values are not, so a shared storage is written
//! once per tensor that holds it.

use super::dtype::DType;
use super::error::{Error, Result};
use std::collections::HashMap;

/// A dict key: a string or an int, the only keys the reader's dicts address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Key {
    Str(String),
    Int(i64),
}

/// A value of the payload. A `Tensor` is an index into the caller's tensor list.
#[derive(Debug)]
pub enum Node {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<Node>),
    List(Vec<Node>),
    Dict(Vec<(Key, Node)>),
    Tensor(usize),
}

/// What the pickle needs of one tensor: its element type and C-order shape. Storage `n` of the
/// archive is the `n`-th tensor.
pub struct Shape<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
}

/// Python's pickler writes a container in batches of this many items.
const BATCH: usize = 1000;

/// `torch.<X>Storage` of an element type.
pub fn storage_class(d: DType) -> &'static str {
    match d {
        DType::Bool => "BoolStorage",
        DType::I8 => "CharStorage",
        DType::U8 => "ByteStorage",
        DType::I16 => "ShortStorage",
        DType::U16 => "UInt16Storage",
        DType::I32 => "IntStorage",
        DType::U32 => "UInt32Storage",
        DType::I64 => "LongStorage",
        DType::U64 => "UInt64Storage",
        DType::F16 => "HalfStorage",
        DType::BF16 => "BFloat16Storage",
        DType::F32 => "FloatStorage",
        DType::F64 => "DoubleStorage",
        DType::C64 => "ComplexFloatStorage",
        DType::C128 => "ComplexDoubleStorage",
    }
}

/// Element strides of a C-contiguous tensor. Matches torch's convention (a zero-size dim counts as 1)
/// and saturates instead of overflowing.
fn torch_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1].saturating_mul(shape[i + 1].max(1));
    }
    s
}

struct Dump<'a> {
    out: Vec<u8>,
    memo: HashMap<(&'static str, &'static str), u32>,
    next: u32,
    tensors: &'a [Shape<'a>],
}

pub fn dump(root: &Node, tensors: &[Shape]) -> Result<Vec<u8>> {
    let mut d = Dump {
        out: vec![0x80, 2],
        memo: HashMap::new(),
        next: 0,
        tensors,
    };
    d.node(root)?;
    d.out.push(b'.');
    Ok(d.out)
}

impl Dump<'_> {
    fn int(&mut self, v: i64) {
        match v {
            0..=0xff => self.out.extend([b'K', v as u8]),
            0x100..=0xffff => {
                self.out.push(b'M');
                self.out.extend((v as u16).to_le_bytes());
            }
            _ if i32::try_from(v).is_ok() => {
                self.out.push(b'J');
                self.out.extend((v as i32).to_le_bytes());
            }
            _ => {
                // The fewest little-endian two's-complement bytes that hold `v`.
                let n = (1..=8)
                    .find(|&n| {
                        n == 8 || (-(1i64 << (8 * n - 1))..(1i64 << (8 * n - 1))).contains(&v)
                    })
                    .unwrap_or(8);
                self.out.extend([0x8a, n as u8]);
                self.out.extend(&v.to_le_bytes()[..n]);
            }
        }
    }

    fn str(&mut self, s: &str) -> Result<()> {
        let n = u32::try_from(s.len()).map_err(|_| {
            Error::Value(format!("a string of {} bytes cannot be pickled", s.len()))
        })?;
        self.out.push(b'X');
        self.out.extend(n.to_le_bytes());
        self.out.extend(s.as_bytes());
        Ok(())
    }

    fn global(&mut self, module: &'static str, name: &'static str) {
        if let Some(&i) = self.memo.get(&(module, name)) {
            self.get(i);
            return;
        }
        self.out.push(b'c');
        self.out.extend(format!("{module}\n{name}\n").bytes());
        let i = self.next;
        self.next += 1;
        self.memo.insert((module, name), i);
        match u8::try_from(i) {
            Ok(b) => self.out.extend([b'q', b]),
            Err(_) => {
                self.out.push(b'r');
                self.out.extend(i.to_le_bytes());
            }
        }
    }

    fn get(&mut self, i: u32) {
        match u8::try_from(i) {
            Ok(b) => self.out.extend([b'h', b]),
            Err(_) => {
                self.out.push(b'j');
                self.out.extend(i.to_le_bytes());
            }
        }
    }

    fn tuple(&mut self, ints: &[usize]) {
        match ints.len() {
            0 => self.out.push(b')'),
            1..=3 => {
                ints.iter().for_each(|&i| self.int(i as i64));
                self.out.push(0x84 + ints.len() as u8);
            }
            _ => {
                self.out.push(b'(');
                ints.iter().for_each(|&i| self.int(i as i64));
                self.out.push(b't');
            }
        }
    }

    fn tensor(&mut self, n: usize) -> Result<()> {
        let t = &self.tensors[n];
        let numel = t
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::Value("a tensor's element count overflows".into()))?;
        // torch has no typed storage class for the unsigned wide ints; it writes `_rebuild_tensor_v3`
        // over an `UntypedStorage` counted in bytes, with the dtype as the last argument.
        let unsigned = match t.dtype {
            DType::U16 => Some("uint16"),
            DType::U32 => Some("uint32"),
            DType::U64 => Some("uint64"),
            _ => None,
        };
        self.global(
            "torch._utils",
            if unsigned.is_some() {
                "_rebuild_tensor_v3"
            } else {
                "_rebuild_tensor_v2"
            },
        );
        self.out.extend(*b"((");
        self.str("storage")?;
        match unsigned {
            Some(_) => self.global("torch.storage", "UntypedStorage"),
            None => self.global("torch", storage_class(t.dtype)),
        }
        self.str(&n.to_string())?;
        self.str("cpu")?;
        let count = if unsigned.is_some() {
            numel.saturating_mul(t.dtype.size())
        } else {
            numel
        };
        self.int(count as i64);
        self.out.extend(*b"tQ");
        self.int(0);
        self.tuple(t.shape);
        self.tuple(&torch_strides(t.shape));
        self.out.push(0x89);
        self.global("collections", "OrderedDict");
        self.out.extend(*b")R");
        if let Some(name) = unsigned {
            self.global("torch", name);
        }
        self.out.extend(*b"tR");
        Ok(())
    }

    fn node(&mut self, v: &Node) -> Result<()> {
        match v {
            Node::None => self.out.push(b'N'),
            Node::Bool(b) => self.out.push(if *b { 0x88 } else { 0x89 }),
            Node::Int(i) => self.int(*i),
            Node::Float(f) => {
                self.out.push(b'G');
                self.out.extend(f.to_be_bytes());
            }
            Node::Str(s) => self.str(s)?,
            Node::Tensor(n) => self.tensor(*n)?,
            Node::Tuple(items) => match items.len() {
                0 => self.out.push(b')'),
                1..=3 => {
                    for x in items {
                        self.node(x)?;
                    }
                    self.out.push(0x84 + items.len() as u8);
                }
                _ => {
                    self.out.push(b'(');
                    for x in items {
                        self.node(x)?;
                    }
                    self.out.push(b't');
                }
            },
            Node::List(items) => {
                self.out.push(b']');
                for batch in items.chunks(BATCH) {
                    self.out.push(b'(');
                    for x in batch {
                        self.node(x)?;
                    }
                    self.out.push(b'e');
                }
            }
            Node::Dict(entries) => {
                self.out.push(b'}');
                for batch in entries.chunks(BATCH) {
                    self.out.push(b'(');
                    for (k, x) in batch {
                        match k {
                            Key::Str(s) => self.str(s)?,
                            Key::Int(i) => self.int(*i),
                        }
                        self.node(x)?;
                    }
                    self.out.push(b'u');
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_follow_torch_and_saturate() {
        assert_eq!(torch_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(torch_strides(&[]), Vec::<usize>::new());
        assert_eq!(torch_strides(&[2, 0, 3]), vec![3, 3, 1]);
        assert_eq!(torch_strides(&[2, usize::MAX, 2]), vec![usize::MAX, 2, 1]);
    }
}
