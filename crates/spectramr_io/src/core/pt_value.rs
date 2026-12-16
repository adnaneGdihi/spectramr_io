//! The values a tensor-only `.pt` pickle can build, and the only callables it may name: the two
//! tensor rebuilds, `collections.OrderedDict` and the `torch.<X>Storage` classes of persistent ids.
//! A tensor exists only after its offset, shape and strides are checked against the storage.

use super::error::Error;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

pub use super::pt_elem::{Elem, storage_elem};
pub use super::pt_ops::{build_check, global, persistent, reduce};

/// A storage named by a persistent id: its key addresses `data/<key>` in the archive. A typed
/// storage counts elements in the persistent id; an `UntypedStorage` (torch >= 2.x, with
/// `_rebuild_tensor_v3`) counts bytes and takes its element type from the tensor that uses it.
#[derive(Debug)]
pub struct StorageRef {
    pub typed: Option<Elem>,
    pub key: Rc<str>,
    pub nbytes: u64,
    pub location: Rc<str>,
}

/// A tensor over a storage: element offset, shape and element strides, all validated.
#[derive(Debug)]
pub struct Tensor {
    pub elem: Elem,
    pub storage: Rc<StorageRef>,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub requires_grad: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Str(Rc<str>),
    Int(i64),
}

/// An insertion-ordered dict. `ordered` marks an `OrderedDict` made by its REDUCE, the only kind
/// a BUILD state may be applied to.
#[derive(Default)]
pub struct Dict {
    pub entries: Vec<(Key, Val)>,
    index: HashMap<Key, usize>,
    pub ordered: bool,
}

impl Dict {
    pub fn get(&self, k: &Key) -> Option<&Val> {
        self.index.get(k).map(|&i| &self.entries[i].1)
    }

    pub fn set(&mut self, k: Key, v: Val) {
        match self.index.get(&k) {
            Some(&i) => self.entries[i].1 = v,
            None => {
                self.index.insert(k.clone(), self.entries.len());
                self.entries.push((k, v));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Callable {
    RebuildV2,
    RebuildV3,
    RebuildParam,
    OrderedDict,
    Storage(Elem),
    Untyped,
    Dtype(Elem),
}

impl Callable {
    pub fn name(self) -> String {
        match self {
            Self::RebuildV2 => "torch._utils._rebuild_tensor_v2".into(),
            Self::RebuildV3 => "torch._utils._rebuild_tensor_v3".into(),
            Self::RebuildParam => "torch._utils._rebuild_parameter".into(),
            Self::OrderedDict => "collections.OrderedDict".into(),
            Self::Storage(e) => format!("torch.{}", e.class),
            Self::Untyped => "torch.storage.UntypedStorage".into(),
            Self::Dtype(e) => format!("torch.{}", e.torch),
        }
    }
}

/// A value of the restricted pickle machine. Containers and text are shared, so a memo GET copies
/// a pointer, not the payload.
#[derive(Clone)]
pub enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Bytes(Rc<[u8]>),
    Tuple(Rc<Items>),
    List(Rc<RefCell<Items>>),
    Dict(Rc<RefCell<Dict>>),
    Storage(Rc<StorageRef>),
    Tensor(Rc<Tensor>),
    Callable(Callable),
}

/// The children of a tuple or list. Its drop is a loop: the derived drop descends one stack frame
/// per nesting level, and a pickle can nest a million levels in a few megabytes.
#[derive(Clone, Default)]
pub struct Items(pub Vec<Val>);

impl std::ops::Deref for Items {
    type Target = Vec<Val>;
    fn deref(&self) -> &Vec<Val> {
        &self.0
    }
}

impl std::ops::DerefMut for Items {
    fn deref_mut(&mut self) -> &mut Vec<Val> {
        &mut self.0
    }
}

impl Drop for Items {
    fn drop(&mut self) {
        dismantle(&mut self.0);
    }
}

impl Drop for Dict {
    fn drop(&mut self) {
        if self.entries.iter().any(|(_, v)| v.is_container()) {
            dismantle(&mut self.entries.drain(..).map(|(_, v)| v).collect());
        }
    }
}

/// Empty `work` without recursing: a container whose last holder this is hands its children to
/// the list, so its own drop finds nothing. Leaves (the usual case) start no loop.
fn dismantle(work: &mut Vec<Val>) {
    if !work.iter().any(Val::is_container) {
        return;
    }
    while let Some(v) = work.pop() {
        match v {
            Val::Tuple(t) => {
                if let Ok(mut items) = Rc::try_unwrap(t) {
                    work.append(&mut items.0);
                }
            }
            Val::List(l) => {
                if let Ok(cell) = Rc::try_unwrap(l) {
                    work.append(&mut cell.into_inner().0);
                }
            }
            Val::Dict(d) => {
                if let Ok(cell) = Rc::try_unwrap(d) {
                    work.extend(cell.into_inner().entries.drain(..).map(|(_, v)| v));
                }
            }
            _ => {}
        }
    }
}

impl Val {
    fn is_container(&self) -> bool {
        matches!(self, Self::Tuple(_) | Self::List(_) | Self::Dict(_))
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Bytes(_) => "bytes",
            Self::Tuple(_) => "tuple",
            Self::List(_) => "list",
            Self::Dict(_) => "dict",
            Self::Storage(_) => "storage",
            Self::Tensor(_) => "tensor",
            Self::Callable(_) => "callable",
        }
    }
}

pub fn refuse(what: &str) -> Error {
    Error::Value(format!(
        "refused pickle {what}: a .pt file may hold only tensors, dicts, lists and tuples; \
         nothing is imported or executed"
    ))
}
