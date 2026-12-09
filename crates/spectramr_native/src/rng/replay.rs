//! The replay store of a draw scope: values a caller injects for the draws of an operation, keyed
//! by `(op, role)`, which the operation reads instead of drawing. Injection checks the key against
//! the table of replayable draws; a value the call never consumes is refused by name at its end.

use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::super::core::refusal_replay::ReplayFault;
use num_complex::Complex;

/// The replayable draws: per operation, the roles it reads from the store.
pub type Legal = &'static [(&'static str, &'static [&'static str])];

/// What the binding accepts: each op is a stage's draw op, each role a value its stage reads
/// through `DrawScope::replayed_as` (`transforms/project/tests_replay.rs` consumes every one).
pub const REPLAYABLE: Legal = &[
    ("CoilDropout", &["keep"]),
    ("ComplementaryRepMasking", &["draws"]),
    ("DigitalTwinDegradation", &["master_seed"]),
    ("FrameDropoutTransform", &["keep"]),
    ("JointKSpaceImageRotation", &["angle", "shift"]),
    ("NonCartesianSimulationTransform", &["noise"]),
    ("OperatorConsistentAugmentation", &["element", "noise"]),
    ("PhaseShiftTransform", &["shift"]),
    ("PhysicsInformedMasking", &["mask"]),
    ("RandomB0Distortion", &["field", "noise", "u"]),
    ("RandomBrightness", &["factors"]),
    ("RandomContrast", &["factors"]),
    ("RandomMotionBlur", &["direction"]),
    ("RandomRicianNoise", &["fields"]),
    ("ResolutionDegradation", &["indices"]),
    ("RetrospectiveImageUndersampling", &["mask"]),
    (
        "Sim2RankDegradationTransform",
        &["draws", "master_seed", "theta"],
    ),
    ("SimulateULFFromQMaps", &["draws"]),
    ("SyntheticLesionTransform", &["lesions"]),
    ("SyntheticMarkerTransform", &["centres"]),
    ("TemporalFlipTransform", &["u"]),
];

#[derive(Clone, Debug)]
struct Slot {
    op: String,
    role: String,
    value: Meta,
    used: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Replay {
    legal: Legal,
    slots: Vec<Slot>,
}

impl Replay {
    pub fn new(legal: Legal) -> Self {
        Replay {
            legal,
            slots: Vec::new(),
        }
    }

    /// Inject `value` for draw `role` of `op`: refused when the key is not replayable or is
    /// already given.
    pub fn inject(&mut self, op: &str, role: &str, value: Meta) -> Result<(), Refusal> {
        let Some((_, roles)) = self.legal.iter().find(|(o, _)| *o == op) else {
            let legal = owned(self.legal.iter().map(|(o, _)| *o));
            return Err(fault(ReplayFault::UnknownOp {
                op: op.to_owned(),
                role: role.to_owned(),
                legal,
            }));
        };
        if !roles.contains(&role) {
            let legal = owned(roles.iter().copied());
            return Err(fault(ReplayFault::UnknownRole {
                op: op.to_owned(),
                role: role.to_owned(),
                legal,
            }));
        }
        if self.slots.iter().any(|s| s.op == op && s.role == role) {
            return Err(fault(ReplayFault::Duplicate {
                op: op.to_owned(),
                role: role.to_owned(),
            }));
        }
        self.slots.push(Slot {
            op: op.to_owned(),
            role: role.to_owned(),
            value,
            used: false,
        });
        Ok(())
    }

    /// The injected value of `(op, role)`, once: marked consumed; a second ask is refused.
    pub(super) fn take(&mut self, op: &str, role: &str) -> Result<Option<&Meta>, Refusal> {
        let Some(s) = self.slots.iter_mut().find(|s| s.op == op && s.role == role) else {
            return Ok(None);
        };
        if s.used {
            return Err(fault(ReplayFault::Reused {
                op: op.to_owned(),
                role: role.to_owned(),
            }));
        }
        s.used = true;
        Ok(Some(&s.value))
    }

    /// Refuses, naming each, the injected values nobody consumed.
    pub fn check_consumed(&self) -> Result<(), Refusal> {
        let names: Vec<(String, String)> = self
            .slots
            .iter()
            .filter(|s| !s.used)
            .map(|s| (s.op.clone(), s.role.clone()))
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        Err(fault(ReplayFault::Unconsumed { names }))
    }
}

/// A type an injected value is read as. `read` gives `None` for a value of another shape, which
/// the scope refuses by name; no read panics on a value's shape.
pub trait Replayed: Sized {
    fn want() -> String;
    fn read(m: &Meta) -> Option<Self>;
    /// One element of a float array, for the types an array can hold.
    fn element(_x: f64) -> Option<Self> {
        None
    }
    /// The elements of a float array of `shape`.
    fn elements(values: &[f64], _shape: &[usize]) -> Option<Vec<Self>> {
        values.iter().map(|&x| Self::element(x)).collect()
    }
}

impl Replayed for f64 {
    fn want() -> String {
        "a number".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Float(x) => Some(*x),
            Meta::Int(i) => Some(*i as f64),
            // A zero-dimensional tensor (`torch.rand(())`) is one number.
            Meta::Floats { shape, values, .. } if shape.is_empty() => match values.as_slice() {
                [x] => Some(*x),
                _ => None,
            },
            _ => None,
        }
    }
    fn element(x: f64) -> Option<Self> {
        Some(x)
    }
}

/// A float32 value: a float64 rounds to nearest, as `float(v)` extracted into a float32 does.
impl Replayed for f32 {
    fn want() -> String {
        "a number".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        f64::read(m).map(|x| x as f32)
    }
    fn element(x: f64) -> Option<Self> {
        Some(x as f32)
    }
}

impl Replayed for i64 {
    fn want() -> String {
        "an int".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Int(i) => Some(*i),
            _ => None,
        }
    }
}

impl Replayed for usize {
    fn want() -> String {
        "a non-negative int".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        i64::read(m).and_then(|i| usize::try_from(i).ok())
    }
}

/// A seed of any width: a 64-bit int, or the decimal text the binding gives for a Python int
/// outside `i64` (text inside the `i64` range is not an int and is refused).
impl Replayed for i128 {
    fn want() -> String {
        "an int".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Int(i) => Some(i128::from(*i)),
            Meta::Str(s) => s
                .parse::<i128>()
                .ok()
                .filter(|v| i64::try_from(*v).is_err()),
            _ => None,
        }
    }
}

impl Replayed for bool {
    fn want() -> String {
        "a bool".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// A complex number as its `(re, im)` pair; an array's last axis of two holds the pairs.
impl Replayed for Complex<f64> {
    fn want() -> String {
        "a complex number".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        let (re, im) = <(f64, f64)>::read(m)?;
        Some(Complex::new(re, im))
    }
    fn elements(values: &[f64], shape: &[usize]) -> Option<Vec<Self>> {
        if shape.last() != Some(&2) {
            return None;
        }
        let (pairs, rest) = values.as_chunks::<2>();
        rest.is_empty()
            .then(|| pairs.iter().map(|&[re, im]| Complex::new(re, im)).collect())
    }
}

impl<T: Replayed> Replayed for Vec<T> {
    fn want() -> String {
        format!("a list of {}", T::want())
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::List(l) | Meta::Tuple(l) => l.iter().map(T::read).collect(),
            Meta::Floats { values, shape, .. } => T::elements(values, shape),
            _ => None,
        }
    }
}

impl<A: Replayed, B: Replayed> Replayed for (A, B) {
    fn want() -> String {
        format!("a pair of {} and {}", A::want(), B::want())
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::List(l) | Meta::Tuple(l) => match l.as_slice() {
                [a, b] => Some((A::read(a)?, B::read(b)?)),
                _ => None,
            },
            _ => None,
        }
    }
}

/// A map of names to values, in the order given.
pub struct Named<T>(pub Vec<(String, T)>);

impl<T: Replayed> Replayed for Named<T> {
    fn want() -> String {
        format!("a dict of {}", T::want())
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Map(entries) => entries
                .iter()
                .map(|(k, v)| Some((k.clone(), T::read(v)?)))
                .collect::<Option<_>>()
                .map(Named),
            _ => None,
        }
    }
}

pub(super) fn wrong_type<T: Replayed>(op: &str, role: &str) -> Refusal {
    fault(ReplayFault::WrongType {
        op: op.to_owned(),
        role: role.to_owned(),
        want: T::want(),
    })
}

fn owned<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    names.map(str::to_owned).collect()
}

fn fault(f: ReplayFault) -> Refusal {
    Refusal::Replay(f)
}
