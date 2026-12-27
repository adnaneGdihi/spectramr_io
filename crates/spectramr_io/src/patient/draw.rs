//! A patient's draws and the record of what was drawn. Every draw is a position in the seed's own
//! stream, in one of three blocks, so the anatomy of a seed does not depend on its pathology.

use crate::rng::Stream;

#[derive(Clone, Copy)]
pub enum Block {
    Anatomy = 0,
    Values = 1,
    Pathology = 2,
}

pub struct Draws {
    stream: Stream,
    next: u64,
}

impl Draws {
    pub fn new(seed: u64, block: Block) -> Self {
        Draws {
            stream: Stream::from_owner_seed(seed),
            next: (block as u64) << 32,
        }
    }

    /// The block of a further disease, `index` its row in the pathology table.
    pub fn further(seed: u64, index: usize) -> Self {
        Draws {
            stream: Stream::from_owner_seed(seed),
            next: (3 + index as u64) << 32,
        }
    }

    /// A block that no disease takes, `block` well above the length of their table.
    pub fn own(seed: u64, block: u64) -> Self {
        Draws {
            stream: Stream::from_owner_seed(seed),
            next: block << 32,
        }
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        let mut v = [0.0];
        self.stream
            .fill_uniform_f64(self.next, &mut v)
            .expect("a block holds 2^32 draws");
        self.next += 1;
        v[0]
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }

    /// `-1` or `1`.
    pub fn side(&mut self) -> f64 {
        if self.unit() < 0.5 { -1.0 } else { 1.0 }
    }

    /// Standard normal.
    pub fn normal(&mut self) -> f64 {
        let mut v = [0.0];
        self.stream
            .fill_normal_f64(self.next, &mut v)
            .expect("a block holds 2^32 draws");
        self.next += 1;
        v[0]
    }
}

/// One value of a patient record.
#[derive(Clone, Debug, PartialEq)]
pub enum Rec {
    F(f64),
    I(i64),
    S(String),
    L(Vec<Rec>),
    M(Record),
}

pub type Record = Vec<(String, Rec)>;

pub fn put(r: &mut Record, key: &str, v: Rec) {
    r.push((key.to_owned(), v));
}

pub fn floats(v: &[f64]) -> Rec {
    Rec::L(v.iter().map(|&x| Rec::F(x)).collect())
}

pub fn get<'a>(r: &'a Record, key: &str) -> Option<&'a Rec> {
    r.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}
