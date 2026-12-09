//! Further shapes a replayed draw takes (`replay::Replayed`): a string (a group name) and a
//! triple (a render's normals and uniforms).

use super::super::core::meta::Meta;
use super::replay::Replayed;

impl Replayed for String {
    fn want() -> String {
        "a str".into()
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::Str(s) => Some(s.clone()),
            _ => None,
        }
    }
}

impl<A: Replayed, B: Replayed, C: Replayed> Replayed for (A, B, C) {
    fn want() -> String {
        format!("a triple of {}, {} and {}", A::want(), B::want(), C::want())
    }
    fn read(m: &Meta) -> Option<Self> {
        match m {
            Meta::List(l) | Meta::Tuple(l) => match l.as_slice() {
                [a, b, c] => Some((A::read(a)?, B::read(b)?, C::read(c)?)),
                _ => None,
            },
            _ => None,
        }
    }
}
