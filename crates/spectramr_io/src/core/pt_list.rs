//! The entries of a `.pt` file, read from the pickle alone (no storage is touched), and the lookup
//! of one entry by its path. A path joins the keys and list or tuple indices from the root with
//! `/`; the root tensor of a bare `.pt` has the empty path. A dict key that contains `/` or is
//! empty cannot be addressed, so the listing refuses it rather than hiding the tensor. A path
//! segment names an int key only when it is that int's rendering (`1`, not `01` or `+1`). A str
//! key and an int key that render alike are refused only when both lead to a tensor; otherwise the
//! one that does owns the path, in the listing and in the lookup alike.

use super::error::{Error, Result};
use super::pt_value::{Key, Tensor, Val};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Containers nest this deep at most in a listing or a key path; deeper structures are refused.
pub const MAX_DEPTH: usize = 64;
/// Values visited at most. A container shared through the memo is walked once per path to it, so
/// 60 levels of `[x, x]` are 2^60 visits from a kilobyte of pickle.
pub const MAX_VISITS: usize = 1 << 22;
/// Tensors listed at most: each entry owns its path, so this bounds the listing's memory.
const MAX_ENTRIES: usize = 1 << 18;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub path: String,
    pub torch_dtype: &'static str,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

/// Every tensor under `root`, in container order. Scalars and strings inside containers are data
/// with no tensor in them and are skipped; a storage or a callable as a value is refused.
pub fn entries(root: &Val) -> Result<Vec<Entry>> {
    let mut out = Vec::new();
    let mut seen = Seen::default();
    walk(root, String::new(), 0, &mut out, &mut seen)?;
    Ok(out)
}

#[derive(Default)]
struct Seen {
    paths: HashSet<String>,
    visits: usize,
}

fn child(path: &str, seg: &str) -> Result<String> {
    if seg.is_empty() || seg.contains('/') {
        return Err(Error::Key(format!(
            "dict key {seg:?} under {path:?} cannot address an entry (empty or containing '/')"
        )));
    }
    Ok(if path.is_empty() {
        seg.to_owned()
    } else {
        format!("{path}/{seg}")
    })
}

fn walk(v: &Val, path: String, depth: usize, out: &mut Vec<Entry>, seen: &mut Seen) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Value(format!(
            "containers nest deeper than {MAX_DEPTH} or are cyclic"
        )));
    }
    seen.visits += 1;
    if seen.visits > MAX_VISITS {
        return Err(Error::Value(format!(
            "shared containers expand to more than {MAX_VISITS} values"
        )));
    }
    match v {
        Val::Tensor(t) => {
            if out.len() >= MAX_ENTRIES {
                return Err(Error::Value(format!(
                    "the archive lists more than {MAX_ENTRIES} entries (shared containers)"
                )));
            }
            if !seen.paths.insert(path.clone()) {
                return Err(shared(&path));
            }
            out.push(entry(&path, t));
            Ok(())
        }
        Val::Dict(d) => {
            let d = d.borrow();
            // Rendered segment -> whether the first key with it listed a tensor.
            let mut segs = HashMap::with_capacity(d.entries.len());
            for (k, val) in &d.entries {
                let seg = match k {
                    Key::Str(s) => s.to_string(),
                    Key::Int(i) => i.to_string(),
                };
                let at = child(&path, &seg)?;
                let before = out.len();
                walk(val, at.clone(), depth + 1, out, seen)?;
                let listed = out.len() > before;
                match segs.get(&seg) {
                    Some(&first) if first && listed => return Err(shared(&at)),
                    Some(_) => {}
                    None => {
                        segs.insert(seg, listed);
                    }
                }
            }
            Ok(())
        }
        Val::List(l) => children(&l.borrow(), &path, depth, out, seen),
        Val::Tuple(t) => children(t, &path, depth, out, seen),
        Val::Storage(_) | Val::Callable(_) => Err(Error::Value(format!(
            "a {} value under {path:?} is not part of a tensor container",
            v.kind()
        ))),
        _ => Ok(()),
    }
}

fn shared(path: &str) -> Error {
    Error::Key(format!("two entries share the path {path:?}"))
}

fn children(
    items: &[Val],
    path: &str,
    depth: usize,
    out: &mut Vec<Entry>,
    seen: &mut Seen,
) -> Result<()> {
    for (i, val) in items.iter().enumerate() {
        walk(val, child(path, &i.to_string())?, depth + 1, out, seen)?;
    }
    Ok(())
}

fn entry(path: &str, t: &Tensor) -> Entry {
    Entry {
        path: path.to_owned(),
        torch_dtype: t.elem.torch,
        shape: t.shape.clone(),
        strides: t.strides.clone(),
    }
}

/// The tensor at `path` (see the module doc). A missing key, an out-of-range index or a path
/// through a non-container is a `KeyError`; a path that ends on a non-tensor is too.
pub fn resolve(root: &Val, path: &str) -> Result<Rc<Tensor>> {
    let mut cur = root.clone();
    if !path.is_empty() {
        let segments = path.split('/').count();
        if segments > MAX_DEPTH {
            return Err(Error::Value(format!(
                "the path has {segments} segments; containers nest deeper than {MAX_DEPTH}"
            )));
        }
        for seg in path.split('/') {
            cur = step(&cur, seg, path)?;
        }
    }
    match cur {
        Val::Tensor(t) => Ok(t),
        other => Err(Error::Key(format!(
            "{path:?} is a {}, not a tensor",
            other.kind()
        ))),
    }
}

fn step(cur: &Val, seg: &str, path: &str) -> Result<Val> {
    let missing = || Error::Key(format!("no entry {path:?} (missing {seg:?})"));
    match cur {
        Val::Dict(d) => {
            let d = d.borrow();
            let by_str = d.get(&Key::Str(Rc::from(seg)));
            let by_int = seg
                .parse::<i64>()
                .ok()
                .filter(|i| i.to_string() == seg)
                .and_then(|i| d.get(&Key::Int(i)));
            match (by_str, by_int) {
                (Some(s), Some(i)) => match (holds_tensor(s, 0)?, holds_tensor(i, 0)?) {
                    (true, true) => Err(shared(path)),
                    (false, true) => Ok(i.clone()),
                    _ => Ok(s.clone()),
                },
                (s, i) => s.or(i).cloned().ok_or_else(missing),
            }
        }
        Val::List(l) => index(&l.borrow(), seg).ok_or_else(missing),
        Val::Tuple(t) => index(t, seg).ok_or_else(missing),
        _ => Err(missing()),
    }
}

/// Whether any tensor lies under `v`, so a lookup resolves a str/int clash as the listing does.
/// Bounded like the listing walk; the clash is rare, so the subtree is not cached.
fn holds_tensor(v: &Val, depth: usize) -> Result<bool> {
    let mut visits = 0;
    holds(v, depth, &mut visits)
}

fn holds(v: &Val, depth: usize, visits: &mut usize) -> Result<bool> {
    if depth > MAX_DEPTH {
        return Err(Error::Value(format!(
            "containers nest deeper than {MAX_DEPTH} or are cyclic"
        )));
    }
    *visits += 1;
    if *visits > MAX_VISITS {
        return Err(Error::Value(format!(
            "shared containers expand to more than {MAX_VISITS} values"
        )));
    }
    let any = |items: &[Val], visits: &mut usize| -> Result<bool> {
        for x in items {
            if holds(x, depth + 1, visits)? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    match v {
        Val::Tensor(_) => Ok(true),
        Val::Dict(d) => {
            let d = d.borrow();
            for (_, x) in &d.entries {
                if holds(x, depth + 1, visits)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Val::List(l) => any(&l.borrow(), visits),
        Val::Tuple(t) => any(t, visits),
        _ => Ok(false),
    }
}

fn index(items: &[Val], seg: &str) -> Option<Val> {
    seg.parse::<usize>()
        .ok()
        .and_then(|i| items.get(i))
        .cloned()
}
