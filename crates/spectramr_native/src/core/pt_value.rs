//! The values a tensor-only `.pt` pickle can build, and the only callables it may name: the two
//! tensor rebuilds, `collections.OrderedDict` and the `torch.<X>Storage` classes of persistent ids.
//! A tensor exists only after its offset, shape and strides are checked against the storage.

use super::dtype::DType;
use super::error::{Error, Result};
use super::pt_rebuild::{rebuild_param, rebuild_tensor, rebuild_tensor_v3};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// `(class, element type, torch spelling)`. `HalfStorage` and `BFloat16Storage` are returned as raw
/// 16-bit words (`DType::U16`); the spelling tells the caller which float they are.
const ELEMS: [(&str, DType, &str); 15] = [
    ("FloatStorage", DType::F32, "float32"),
    ("DoubleStorage", DType::F64, "float64"),
    ("HalfStorage", DType::U16, "float16"),
    ("BFloat16Storage", DType::U16, "bfloat16"),
    ("LongStorage", DType::I64, "int64"),
    ("IntStorage", DType::I32, "int32"),
    ("ShortStorage", DType::I16, "int16"),
    ("CharStorage", DType::I8, "int8"),
    ("ByteStorage", DType::U8, "uint8"),
    ("BoolStorage", DType::Bool, "bool"),
    ("ComplexFloatStorage", DType::C64, "complex64"),
    ("ComplexDoubleStorage", DType::C128, "complex128"),
    ("UInt16Storage", DType::U16, "uint16"),
    ("UInt32Storage", DType::U32, "uint32"),
    ("UInt64Storage", DType::U64, "uint64"),
];

/// One `torch.<X>Storage` class: its element type and its torch dtype name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Elem {
    pub class: &'static str,
    pub dtype: DType,
    pub torch: &'static str,
}

pub fn storage_elem(name: &str) -> Option<Elem> {
    ELEMS
        .iter()
        .find(|e| e.0 == name)
        .map(|&(class, dtype, torch)| Elem {
            class,
            dtype,
            torch,
        })
}

/// A `torch.<dtype>` global (the 7th argument of `_rebuild_tensor_v3`), by its torch spelling.
pub fn dtype_elem(name: &str) -> Option<Elem> {
    ELEMS
        .iter()
        .find(|e| e.2 == name)
        .map(|&(class, dtype, torch)| Elem {
            class,
            dtype,
            torch,
        })
}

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

/// The allowlisted callable for `module.name`, or `None` (the caller refuses it by name).
pub fn global(module: &str, name: &str) -> Option<Callable> {
    match (module, name) {
        ("torch._utils", "_rebuild_tensor_v2") => Some(Callable::RebuildV2),
        ("torch._utils", "_rebuild_tensor_v3") => Some(Callable::RebuildV3),
        ("torch._utils", "_rebuild_parameter") => Some(Callable::RebuildParam),
        ("collections", "OrderedDict") => Some(Callable::OrderedDict),
        ("torch.storage", "UntypedStorage") => Some(Callable::Untyped),
        ("torch", n) => storage_elem(n)
            .map(Callable::Storage)
            .or_else(|| dtype_elem(n).map(Callable::Dtype)),
        _ => None,
    }
}

/// `REDUCE`: rebuilds a tensor, a parameter or an OrderedDict. Any other callable is refused.
pub fn reduce(callable: &Val, args: &Val) -> Result<Val> {
    let Val::Callable(c) = callable else {
        return Err(refuse(&format!("REDUCE of a {} value", callable.kind())));
    };
    let Val::Tuple(a) = args else {
        return Err(refuse(&format!(
            "REDUCE of {} with non-tuple arguments",
            c.name()
        )));
    };
    match c {
        Callable::RebuildV2 => rebuild_tensor(a),
        Callable::RebuildV3 => rebuild_tensor_v3(a),
        Callable::RebuildParam => rebuild_param(a),
        Callable::OrderedDict if a.is_empty() => {
            let mut d = Dict::default();
            d.ordered = true;
            Ok(Val::Dict(Rc::new(RefCell::new(d))))
        }
        Callable::OrderedDict => Err(refuse("OrderedDict with arguments")),
        Callable::Storage(_) | Callable::Untyped | Callable::Dtype(_) => {
            Err(refuse(&format!("REDUCE of {}", c.name())))
        }
    }
}

/// `BUILD`: torch sets an OrderedDict's `_metadata` this way. Only that target and a dict state
/// are accepted; the state (inert version data) is dropped, not applied.
pub fn build_check(target: &Val, state: &Val) -> Result<()> {
    match (target, state) {
        (Val::Dict(d), Val::Dict(_)) if d.borrow().ordered => Ok(()),
        _ => Err(refuse(
            "BUILD on anything but an OrderedDict with a dict state",
        )),
    }
}

/// `BINPERSID`: `('storage', torch.<X>Storage, key, location, numel)` is the only persistent id.
pub fn persistent(pid: &Val) -> Result<Val> {
    let Val::Tuple(t) = pid else {
        return Err(refuse("persistent id that is not a tuple"));
    };
    match t.as_slice() {
        [
            Val::Str(tag),
            Val::Callable(class),
            Val::Str(key),
            Val::Str(loc),
            Val::Int(n),
        ] if &**tag == "storage" && matches!(class, Callable::Storage(_) | Callable::Untyped) => {
            let n = u64::try_from(*n)
                .map_err(|_| Error::Value(format!("storage {key} has a negative numel")))?;
            let (typed, nbytes) = match class {
                Callable::Storage(e) => (Some(*e), n.checked_mul(e.dtype.size() as u64)),
                _ => (None, Some(n)),
            };
            let nbytes =
                nbytes.ok_or_else(|| Error::Value(format!("storage {key} size overflows")))?;
            Ok(Val::Storage(Rc::new(StorageRef {
                typed,
                key: key.clone(),
                nbytes,
                location: loc.clone(),
            })))
        }
        [Val::Str(tag), ..] if &**tag != "storage" => Err(refuse(&format!(
            "persistent id {tag:?} (only \"storage\" is accepted)"
        ))),
        _ => Err(refuse("persistent id of an unexpected shape")),
    }
}
