//! The byte cursor, the value stack, the memo and the item budget of the restricted pickle
//! machine (`pt_pickle`): each helper either makes progress or raises, and every limit refuses.

use super::error::{Error, Result};
use super::pt_value::{Key, Val, global};

pub const MAX_STACK: usize = 4096;
pub const MAX_MEMO: usize = 1 << 20;
pub const MAX_ITEMS: usize = 1 << 22;

/// A malformed-input error (a `ValueError`).
pub fn bad(what: &str) -> Error {
    Error::Value(format!("malformed .pt pickle: {what}"))
}

impl super::pt_pickle::Vm<'_> {
    pub(super) fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or_else(|| bad("truncated"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub(super) fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| bad("truncated"))
    }

    pub(super) fn line(&mut self) -> Result<String> {
        let rest = &self.data[self.pos..];
        let n = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| bad("unterminated line"))?;
        let s = std::str::from_utf8(&rest[..n])
            .map_err(|_| bad("non-UTF-8 global name"))?
            .to_owned();
        self.pos += n + 1;
        Ok(s)
    }

    pub(super) fn len(&mut self, n: u64) -> Result<usize> {
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.data.len())
            .ok_or_else(|| bad("length past the input"))
    }

    pub(super) fn push(&mut self, v: Val) -> Result<()> {
        if self.stack.len() >= MAX_STACK {
            return Err(bad(&format!("stack deeper than {MAX_STACK}")));
        }
        self.stack.push(v);
        Ok(())
    }

    /// Values above the innermost open MARK are the only ones an opcode may take.
    pub(super) fn floor(&self) -> usize {
        self.marks.last().copied().unwrap_or(0)
    }

    pub(super) fn pop(&mut self) -> Result<Val> {
        if !self.marks.is_empty() && self.stack.len() <= self.floor() {
            return Err(bad("the stack was popped below its MARK"));
        }
        self.stack.pop().ok_or_else(|| bad("stack underflow"))
    }

    pub(super) fn top(&self) -> Result<&Val> {
        self.stack.last().ok_or_else(|| bad("stack underflow"))
    }

    pub(super) fn count(&mut self, n: usize) -> Result<()> {
        self.items = self.items.saturating_add(n);
        if self.items > MAX_ITEMS {
            return Err(bad(&format!("more than {MAX_ITEMS} items")));
        }
        Ok(())
    }

    pub(super) fn mark(&mut self) -> Result<usize> {
        self.marks.pop().ok_or_else(|| bad("no MARK"))
    }

    pub(super) fn put(&mut self, idx: u32, v: Val) -> Result<()> {
        if !self.memo.contains_key(&idx) && self.memo.len() >= MAX_MEMO {
            return Err(bad(&format!("memo larger than {MAX_MEMO} entries")));
        }
        self.memo.insert(idx, v);
        Ok(())
    }

    pub(super) fn get(&mut self, idx: u32) -> Result<()> {
        let v = self
            .memo
            .get(&idx)
            .cloned()
            .ok_or_else(|| bad(&format!("GET of empty memo slot {idx}")))?;
        self.push(v)
    }

    pub(super) fn global(&mut self, module: &str, name: &str) -> Result<()> {
        match global(module, name) {
            Some(c) => self.push(Val::Callable(c)),
            None => Err(Error::Value(format!(
                "refused pickle global {module}.{name}: only torch tensor rebuilds, \
                 OrderedDict and torch storage classes are accepted; nothing is imported or executed"
            ))),
        }
    }

    pub(super) fn int_le(&mut self, n: usize) -> Result<Val> {
        if n > 8 {
            return Err(bad(&format!("integer of {n} bytes (limit 8)")));
        }
        let bytes = self.take(n)?.to_vec();
        let fill = if bytes.last().is_some_and(|b| b & 0x80 != 0) {
            0xff
        } else {
            0
        };
        let mut buf = [fill; 8];
        buf[..n].copy_from_slice(&bytes);
        Ok(Val::Int(i64::from_le_bytes(buf)))
    }

    pub(super) fn set_item(&mut self, k: Val, v: Val) -> Result<()> {
        let key = match k {
            Val::Str(s) => Key::Str(s),
            Val::Int(i) => Key::Int(i),
            other => return Err(bad(&format!("dict key of type {}", other.kind()))),
        };
        self.count(1)?;
        let Val::Dict(d) = self.top()? else {
            return Err(bad("SETITEM on a non-dict"));
        };
        d.borrow_mut().set(key, v);
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<Val> {
        if self.stack.len() != 1 || !self.marks.is_empty() {
            return Err(bad("STOP with other values on the stack"));
        }
        if self.pos != self.data.len() {
            return Err(bad("bytes after STOP"));
        }
        self.stack.pop().ok_or_else(|| bad("empty stack"))
    }
}
