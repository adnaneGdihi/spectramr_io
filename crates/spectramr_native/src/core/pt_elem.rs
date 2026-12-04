//! The torch element table: each `torch.<X>Storage` class with its element type and its
//! `torch.<dtype>` spelling, found by either name.

use super::dtype::DType;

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
