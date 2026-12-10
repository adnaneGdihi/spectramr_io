//! A metadata value: the types a subject carries besides images, and the type of an injected draw.
//! It lives in base so the random-stream floor can hold a value without naming the sample model.

#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    List(Vec<Meta>),
    /// The values below are what a history record needs to rebuild a transform's arguments.
    None,
    Tuple(Vec<Meta>),
    Map(Vec<(String, Meta)>),
    /// A float64 (or, `f32`, float32) numpy array; float32 values are held exactly.
    Floats {
        shape: Vec<usize>,
        values: Vec<f64>,
        f32: bool,
    },
}
