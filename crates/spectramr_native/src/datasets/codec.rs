//! The byte encoding of a dataset index: one canonical form, so the same index always gives the
//! same bytes and the same digest. Integers are little-endian u64/i64, strings length-prefixed
//! UTF-8, every value tagged. Decoding checks every length against the buffer and refuses an
//! unknown tag, trailing bytes or a nesting deeper than 64.

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;

const MAX_DEPTH: usize = 64;

#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    pub fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }

    pub fn opt_i64(&mut self, v: Option<i64>) {
        match v {
            None => self.0.push(0),
            Some(x) => {
                self.0.push(1);
                self.u64(x as u64);
            }
        }
    }

    pub fn pairs<T>(&mut self, v: &[(String, T)], mut f: impl FnMut(&mut Self, &T)) {
        self.u64(v.len() as u64);
        for (k, x) in v {
            self.str(k);
            f(self, x);
        }
    }

    pub fn meta(&mut self, m: &Meta) {
        match m {
            Meta::None => self.0.push(b'N'),
            Meta::Bool(b) => self.0.extend_from_slice(&[b'B', u8::from(*b)]),
            Meta::Int(i) => {
                self.0.push(b'I');
                self.u64(*i as u64);
            }
            Meta::Float(x) => {
                self.0.push(b'F');
                self.u64(x.to_bits());
            }
            Meta::Str(s) => {
                self.0.push(b'S');
                self.str(s);
            }
            Meta::List(v) | Meta::Tuple(v) => {
                self.0.push(if matches!(m, Meta::List(_)) {
                    b'L'
                } else {
                    b'T'
                });
                self.u64(v.len() as u64);
                v.iter().for_each(|x| self.meta(x));
            }
            Meta::Map(v) => {
                self.0.push(b'M');
                self.pairs(v, |w, x| w.meta(x));
            }
            Meta::Floats { shape, values, f32 } => {
                self.0.extend_from_slice(&[b'A', u8::from(*f32)]);
                self.u64(shape.len() as u64);
                shape.iter().for_each(|&d| self.u64(d as u64));
                self.u64(values.len() as u64);
                values.iter().for_each(|x| self.u64(x.to_bits()));
            }
        }
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

fn corrupt(what: &str) -> Error {
    Error::Value(format!("dataset index bytes are corrupt: {what}"))
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, at: 0 }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| corrupt("a length runs past the end"))?;
        let s = &self.buf[self.at..end];
        self.at = end;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().map_err(|_| corrupt("u64"))?;
        Ok(u64::from_le_bytes(b))
    }

    /// A count, bounded by the bytes left (each counted item takes at least one byte).
    pub fn count(&mut self) -> Result<usize> {
        let n = self.u64()?;
        if n > (self.buf.len() - self.at) as u64 {
            return Err(corrupt("a count exceeds the bytes left"));
        }
        Ok(n as usize)
    }

    pub fn str(&mut self) -> Result<String> {
        let n = self.count()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| corrupt("a string is not UTF-8"))
    }

    pub fn opt_i64(&mut self) -> Result<Option<i64>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u64()? as i64)),
            _ => Err(corrupt("an optional flag is not 0 or 1")),
        }
    }

    pub fn pairs<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<(String, T)>> {
        let n = self.count()?;
        (0..n).map(|_| Ok((self.str()?, f(self)?))).collect()
    }

    pub fn meta(&mut self) -> Result<Meta> {
        self.meta_at(0)
    }

    fn meta_at(&mut self, depth: usize) -> Result<Meta> {
        if depth > MAX_DEPTH {
            return Err(corrupt("values nest deeper than 64"));
        }
        Ok(match self.u8()? {
            b'N' => Meta::None,
            b'B' => match self.u8()? {
                0 => Meta::Bool(false),
                1 => Meta::Bool(true),
                _ => return Err(corrupt("a bool is not 0 or 1")),
            },
            b'I' => Meta::Int(self.u64()? as i64),
            b'F' => Meta::Float(f64::from_bits(self.u64()?)),
            b'S' => Meta::Str(self.str()?),
            t @ (b'L' | b'T') => {
                let n = self.count()?;
                let v = (0..n)
                    .map(|_| self.meta_at(depth + 1))
                    .collect::<Result<_>>()?;
                if t == b'L' {
                    Meta::List(v)
                } else {
                    Meta::Tuple(v)
                }
            }
            b'M' => Meta::Map(self.pairs(|r| r.meta_at(depth + 1))?),
            b'A' => {
                let f32 = self.u8()? != 0;
                let nd = self.count()?;
                let shape = (0..nd)
                    .map(|_| self.u64().map(|d| d as usize))
                    .collect::<Result<Vec<_>>>()?;
                let n = self.count()?;
                if shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) != Some(n) {
                    return Err(corrupt("an array's shape does not hold its values"));
                }
                let values = (0..n)
                    .map(|_| self.u64().map(f64::from_bits))
                    .collect::<Result<_>>()?;
                Meta::Floats { shape, values, f32 }
            }
            t => return Err(corrupt(&format!("unknown value tag {t:#04x}"))),
        })
    }

    pub fn finish(&self) -> Result<()> {
        if self.at != self.buf.len() {
            return Err(corrupt("trailing bytes after the index"));
        }
        Ok(())
    }
}
