//! The restricted pickle machine of a `.pt` archive's `data.pkl`. It runs the opcodes `torch.save`
//! writes for tensors and state dicts (protocol 2, plus the protocol-4 framing and STACK_GLOBAL)
//! and refuses every other opcode and every global outside `pt_value::global`, naming it. Nothing
//! is imported, called or constructed. Limits refuse rather than truncate (`pt_vm`). Input size is
//! capped by the caller (`pt_archive`).

use super::error::{Error, Result};
use super::pt_value::{Dict, Items, Val, build_check, persistent, reduce};
use super::pt_vm::{MAX_STACK, bad};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub const MAX_PICKLE_BYTES: usize = 64 << 20;

pub struct Vm<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub stack: Vec<Val>,
    pub marks: Vec<usize>,
    pub memo: HashMap<u32, Val>,
    pub items: usize,
    /// Containers that another value holds (see `pt_vm::link`).
    pub held: HashSet<*const ()>,
}

/// The root value of a complete pickle: exactly one value on the stack, then STOP, then the end.
pub fn load(data: &[u8]) -> Result<Val> {
    if data.len() > MAX_PICKLE_BYTES {
        return Err(Error::Value(format!(
            "data.pkl is {} bytes (limit {MAX_PICKLE_BYTES})",
            data.len()
        )));
    }
    let mut vm = Vm {
        data,
        pos: 0,
        stack: Vec::new(),
        marks: Vec::new(),
        memo: HashMap::new(),
        items: 0,
        held: HashSet::new(),
    };
    vm.run()
}

impl Vm<'_> {
    fn run(&mut self) -> Result<Val> {
        loop {
            let op = self.arr::<1>()?[0];
            match op {
                b'.' => return self.finish(),
                0x80 => {
                    let v = self.arr::<1>()?[0];
                    if v > 5 {
                        return Err(bad(&format!("protocol {v} (limit 5)")));
                    }
                }
                0x95 => {
                    self.arr::<8>()?;
                }
                b'(' => {
                    if self.marks.len() >= MAX_STACK {
                        return Err(bad(&format!("more than {MAX_STACK} open MARKs")));
                    }
                    self.marks.push(self.stack.len());
                }
                b'0' => {
                    self.pop()?;
                }
                b'2' => {
                    let t = self.top()?.clone();
                    self.push(t)?;
                }
                b'N' => self.push(Val::None)?,
                0x88 => self.push(Val::Bool(true))?,
                0x89 => self.push(Val::Bool(false))?,
                b'K' => {
                    let b = self.arr::<1>()?[0];
                    self.push(Val::Int(b.into()))?;
                }
                b'M' => {
                    let b = u16::from_le_bytes(self.arr()?);
                    self.push(Val::Int(b.into()))?;
                }
                b'J' => {
                    let b = i32::from_le_bytes(self.arr()?);
                    self.push(Val::Int(b.into()))?;
                }
                b'G' => {
                    let b = f64::from_be_bytes(self.arr()?);
                    self.push(Val::Float(b))?;
                }
                0x8a => {
                    let n = self.arr::<1>()?[0] as usize;
                    let v = self.int_le(n)?;
                    self.push(v)?;
                }
                0x8b => {
                    let n = i32::from_le_bytes(self.arr()?);
                    let n = usize::try_from(n).map_err(|_| bad("negative LONG4 length"))?;
                    let v = self.int_le(n)?;
                    self.push(v)?;
                }
                b'X' | 0x8c | 0x8d | b'B' | b'C' | 0x8e => {
                    let n = match op {
                        b'X' | b'B' => u32::from_le_bytes(self.arr()?) as u64,
                        0x8c | b'C' => self.arr::<1>()?[0] as u64,
                        _ => u64::from_le_bytes(self.arr()?),
                    };
                    let n = self.len(n)?;
                    let raw = self.take(n)?.to_vec();
                    let v = if matches!(op, b'X' | 0x8c | 0x8d) {
                        Val::Str(
                            std::str::from_utf8(&raw)
                                .map_err(|_| bad("non-UTF-8 string"))?
                                .into(),
                        )
                    } else {
                        Val::Bytes(raw.into())
                    };
                    self.push(v)?;
                }
                b']' => self.push(Val::List(Rc::default()))?,
                b'}' => self.push(Val::Dict(Rc::new(RefCell::new(Dict::default()))))?,
                b')' => self.push(Val::Tuple(Rc::default()))?,
                b'a' => {
                    let item = self.pop()?;
                    self.count(1)?;
                    let target = self.top()?.clone();
                    let Val::List(l) = &target else {
                        return Err(bad("APPEND on a non-list"));
                    };
                    self.link(&target, &item)?;
                    l.borrow_mut().push(item);
                }
                b'e' => {
                    let m = self.mark()?;
                    let items = self.stack.split_off(m);
                    self.count(items.len())?;
                    let target = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| bad("APPENDS on a non-list"))?;
                    let Val::List(l) = &target else {
                        return Err(bad("APPENDS on a non-list"));
                    };
                    for item in &items {
                        self.link(&target, item)?;
                    }
                    l.borrow_mut().extend(items);
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    self.set_item(k, v)?;
                }
                b'u' => {
                    let m = self.mark()?;
                    let mut items = self.stack.split_off(m).into_iter();
                    if !items.len().is_multiple_of(2) {
                        return Err(bad("SETITEMS with an odd number of items"));
                    }
                    self.count(items.len() / 2)?;
                    while let (Some(k), Some(v)) = (items.next(), items.next()) {
                        self.set_item(k, v)?;
                    }
                }
                b't' => {
                    let m = self.mark()?;
                    let items = self.stack.split_off(m);
                    self.count(items.len())?;
                    self.hold(&items);
                    self.push(Val::Tuple(Rc::new(Items(items))))?;
                }
                0x85..=0x87 => {
                    let n = usize::from(op - 0x84);
                    let at = self
                        .stack
                        .len()
                        .checked_sub(n)
                        .filter(|&at| at >= self.floor())
                        .ok_or_else(|| bad("stack underflow"))?;
                    let items = self.stack.split_off(at);
                    self.count(n)?;
                    self.hold(&items);
                    self.push(Val::Tuple(Rc::new(Items(items))))?;
                }
                b'q' => {
                    let i = self.arr::<1>()?[0];
                    let v = self.top()?.clone();
                    self.put(i.into(), v)?;
                }
                b'r' => {
                    let i = u32::from_le_bytes(self.arr()?);
                    let v = self.top()?.clone();
                    self.put(i, v)?;
                }
                0x94 => {
                    let v = self.top()?.clone();
                    let i = u32::try_from(self.memo.len()).map_err(|_| bad("memo index"))?;
                    self.put(i, v)?;
                }
                b'h' => {
                    let i = self.arr::<1>()?[0];
                    self.get(i.into())?;
                }
                b'j' => {
                    let i = u32::from_le_bytes(self.arr()?);
                    self.get(i)?;
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.global(&module, &name)?;
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    let (Val::Str(m), Val::Str(n)) = (module, name) else {
                        return Err(bad("STACK_GLOBAL without two strings"));
                    };
                    self.global(&m, &n)?;
                }
                b'R' => {
                    let args = self.pop()?;
                    let callable = self.pop()?;
                    let v = reduce(&callable, &args)?;
                    self.push(v)?;
                }
                b'Q' => {
                    let pid = self.pop()?;
                    let v = persistent(&pid)?;
                    self.push(v)?;
                }
                b'b' => {
                    let state = self.pop()?;
                    build_check(self.top()?, &state)?;
                }
                other => {
                    return Err(Error::Value(format!(
                        "refused pickle opcode 0x{other:02x} ({}): not used by torch's tensor \
                         format; nothing is executed",
                        char::from(other).escape_default()
                    )));
                }
            }
        }
    }
}
