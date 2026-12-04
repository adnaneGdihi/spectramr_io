//! The restricted pickle machine and the tensor checks, on hand-built pickles: each refusal names
//! its callable or limit, and nothing is imported or called.

use super::error::Error;
use super::pt_list::{entries, resolve};
use super::pt_pickle::load;
use super::pt_rebuild::tensor;
use super::pt_value::{StorageRef, Val, storage_elem};
use std::rc::Rc;

fn glob(module: &str, name: &str) -> Vec<u8> {
    let mut v = vec![b'c'];
    v.extend(module.as_bytes());
    v.push(b'\n');
    v.extend(name.as_bytes());
    v.push(b'\n');
    v
}

fn short(s: &str) -> Vec<u8> {
    let mut v = vec![0x8c, s.len() as u8];
    v.extend(s.as_bytes());
    v
}

/// A tuple of small ints, written as `(`, `K n`..., `t`.
fn ints(v: &[u8]) -> Vec<u8> {
    let mut o = vec![b'('];
    for x in v {
        o.extend([b'K', *x]);
    }
    o.push(b't');
    o
}

/// `('storage', torch.FloatStorage, '0', 'cpu', numel)` followed by BINPERSID.
fn float_storage(numel: u8) -> Vec<u8> {
    let mut o = vec![b'('];
    o.extend(short("storage"));
    o.extend(glob("torch", "FloatStorage"));
    o.extend(short("0"));
    o.extend(short("cpu"));
    o.extend([b'K', numel, b't', b'Q']);
    o
}

/// `_rebuild_tensor_v2(storage, offset, size, stride, False, None)` on a float storage of `numel`.
fn rebuild(numel: u8, offset: u8, size: &[u8], stride: &[u8]) -> Vec<u8> {
    let mut o = vec![0x80, 2];
    o.extend(glob("torch._utils", "_rebuild_tensor_v2"));
    o.push(b'(');
    o.extend(float_storage(numel));
    o.extend([b'K', offset]);
    o.extend(ints(size));
    o.extend(ints(stride));
    o.extend([0x89, b'N', b't', b'R', b'.']);
    o
}

fn refusal(data: &[u8]) -> String {
    match load(data) {
        Err(Error::Value(m)) => m,
        Err(e) => panic!("expected a ValueError, got {e}"),
        Ok(_) => panic!("expected a refusal"),
    }
}

#[test]
fn refuses_a_global_and_names_it() {
    let mut d = vec![0x80, 2];
    d.extend(glob("os", "system"));
    d.extend_from_slice(b".");
    let m = refusal(&d);
    assert!(m.contains("refused pickle global os.system"), "{m}");
}

#[test]
fn refuses_stack_global_with_protocol_four_framing() {
    let mut d = vec![0x80, 4];
    d.extend(short("posix"));
    d.extend(short("system"));
    d.extend([0x93, b'.']);
    assert!(refusal(&d).contains("posix.system"));
}

#[test]
fn refuses_object_construction_and_build_on_plain_dicts() {
    assert!(refusal(&[0x80, 2, b'}', 0x81, b'.']).contains("0x81"));
    assert!(refusal(&[0x80, 2, b'}', b'}', b'b', b'.']).contains("BUILD"));
}

#[test]
fn accepts_an_ordered_dict_built_by_reduce() {
    let mut d = vec![0x80, 2];
    d.extend(glob("collections", "OrderedDict"));
    d.extend_from_slice(b")R.");
    assert!(matches!(load(&d), Ok(Val::Dict(_))));
}

#[test]
fn reduce_of_a_non_tensor_callable_is_refused_by_the_reduce_path() {
    let mut d = vec![0x80, 2];
    d.extend(glob("torch", "FloatStorage"));
    d.extend_from_slice(b")R.");
    assert!(refusal(&d).contains("torch.FloatStorage"));
}

#[test]
fn rebuilds_a_contiguous_tensor_and_a_view() {
    match load(&rebuild(12, 0, &[3, 4], &[4, 1])) {
        Ok(Val::Tensor(t)) => assert_eq!(
            (t.shape.as_slice(), t.strides.as_slice()),
            (&[3, 4][..], &[4, 1][..])
        ),
        _ => panic!("contiguous tensor did not build"),
    }
    assert!(matches!(
        load(&rebuild(12, 2, &[2, 3], &[4, 1])),
        Ok(Val::Tensor(_))
    ));
}

#[test]
fn refuses_a_tensor_that_reaches_past_its_storage() {
    assert!(refusal(&rebuild(11, 0, &[3, 4], &[4, 1])).contains("reaches element 11"));
    assert!(refusal(&rebuild(4, 0, &[5], &[1])).contains("reaches element 4"));
}

#[test]
fn refuses_a_wrong_persistent_tag_and_bad_integers() {
    let mut d = vec![0x80, 2, b'('];
    d.extend(short("module"));
    d.extend(glob("torch", "FloatStorage"));
    d.extend_from_slice(b"tQ.");
    assert!(refusal(&d).contains("\"module\""));
    let big = vec![0x80, 2, 0x8a, 9, 0, 0, 0, 0, 0, 0, 0, 0, 1, b'.'];
    assert!(refusal(&big).contains("integer of 9 bytes"));
}

#[test]
fn refuses_memo_misses_trailing_bytes_and_stack_overflow() {
    assert!(refusal(&[0x80, 2, b'h', 0, b'.']).contains("empty memo slot 0"));
    assert!(refusal(&[0x80, 2, b'N', b'.', 0]).contains("after STOP"));
    let mut deep = vec![0x80, 2];
    deep.extend(vec![b']'; 5000]);
    deep.push(b'.');
    assert!(refusal(&deep).contains("stack deeper"));
    assert!(refusal(&[0x80, 6, b'N', b'.']).contains("protocol 6"));
}

#[test]
fn tensor_checks_use_checked_arithmetic() {
    let elem = storage_elem("FloatStorage").expect("float storage");
    let st = Rc::new(StorageRef {
        typed: Some(elem),
        key: "0".into(),
        nbytes: 16,
        location: "cpu".into(),
    });
    let ok = |o, s: Vec<usize>, t: Vec<usize>| tensor(&st, elem, o, s, t, false).is_ok();
    assert!(!ok(usize::MAX, vec![2], vec![1]));
    assert!(!ok(0, vec![usize::MAX, 2], vec![1, 1]));
    assert!(ok(0, vec![2, 2], vec![2, 1]));
    assert!(!ok(0, vec![2], vec![1, 1]));
    assert!(!ok(0, vec![5], vec![1]));
}

#[test]
fn a_stack_popped_below_its_mark_is_refused_not_a_panic() {
    // NONE, MARK, POP: the pop itself is refused, so refilling the stack cannot hide it.
    for tail in [&b"N(0t."[..], &b"](0e."[..], &b"}(0u."[..], &b"N(0Nt."[..]] {
        let mut d = vec![0x80, 2];
        d.extend_from_slice(tail);
        match load(&d) {
            Err(Error::Value(m)) => assert!(m.contains("below its MARK"), "{m}"),
            other => panic!("{tail:?}: expected a refusal, got {:?}", other.is_ok()),
        }
    }
}

/// `depth` lists, each holding the previous one, built with a stack two values deep.
fn nested(depth: usize) -> Vec<u8> {
    let mut d = vec![0x80, 2, b']'];
    for _ in 0..depth {
        d.extend_from_slice(b"q\x000]h\x00a");
    }
    d.push(b'.');
    d
}

#[test]
fn a_million_nested_lists_are_dropped_without_recursion() {
    // Every place a value can die: the returned root, the machine's stack and memo when a pickle
    // ends early, and mid-run when POP and a memo overwrite release the last holders.
    let deep = nested(1_000_000);
    drop(load(&deep).unwrap());
    let body = &deep[..deep.len() - 1];
    assert!(load(body).is_err());
    let mut released = body.to_vec();
    released.extend_from_slice(b"0Nq\x00.");
    assert!(matches!(load(&released), Ok(Val::None)));
}

#[test]
fn a_shared_container_cannot_make_the_listing_walk_exponential() {
    // 30 levels of `[x, x]`: 2^30 paths from 300 bytes.
    let mut d = vec![0x80, 2, b']'];
    for _ in 0..30 {
        d.extend_from_slice(b"q\x000](h\x00h\x00e");
    }
    d.push(b'.');
    let root = load(&d).unwrap();
    match entries(&root) {
        Err(Error::Value(m)) => assert!(m.contains("shared containers"), "{m}"),
        other => panic!("expected a refusal, got {:?}", other.map(|e| e.len())),
    }
}

/// `{"1": a, 1: b}` with `b` given: both keys render as the path `1`.
fn str_and_int_keys(b: &[u8]) -> Vec<u8> {
    let t = rebuild(4, 0, &[4], &[1]);
    let mut d = vec![0x80, 2, b'}', b'('];
    d.extend(short("1"));
    d.extend_from_slice(&t[2..t.len() - 1]);
    d.extend([b'K', 1]);
    d.extend_from_slice(b);
    d.extend_from_slice(b"u.");
    d
}

#[test]
fn a_path_shared_by_a_str_and_an_int_key_is_refused_by_listing_and_lookup() {
    let t = rebuild(4, 0, &[4], &[1]);
    let tensor = &t[2..t.len() - 1];
    let mut nested = vec![b'}', b'('];
    nested.extend(short("x"));
    nested.extend_from_slice(tensor);
    nested.push(b'u');
    for b in [tensor, &nested[..]] {
        let root = load(&str_and_int_keys(b)).unwrap();
        assert!(matches!(entries(&root), Err(Error::Key(m)) if m.contains("share the path")));
        assert!(matches!(resolve(&root, "1"), Err(Error::Key(m)) if m.contains("share the path")));
    }
}

/// A tensor's pickle body (no protocol header, no STOP), told apart by its storage offset.
fn body(offset: u8) -> Vec<u8> {
    let t = rebuild(8, offset, &[4], &[1]);
    t[2..t.len() - 1].to_vec()
}

/// `{k: v, ...}` from pre-encoded key and value bodies, as a whole pickle.
fn dict(items: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let mut d = vec![0x80, 2];
    d.extend(dict_body(items));
    d.push(b'.');
    d
}

fn dict_body(items: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let mut d = vec![b'}', b'('];
    for (k, v) in items {
        d.extend_from_slice(k);
        d.extend_from_slice(v);
    }
    d.push(b'u');
    d
}

fn int_key(i: i32) -> Vec<u8> {
    let mut k = vec![b'J'];
    k.extend(i.to_le_bytes());
    k
}

fn offset_at(root: &Val, path: &str) -> usize {
    resolve(root, path)
        .unwrap_or_else(|e| panic!("{path:?}: {e}"))
        .offset
}

#[test]
fn an_int_key_answers_only_its_own_rendering() {
    // {"01": t0, 1: t1}: two distinct paths; "01" must not reach int 1.
    let root = load(&dict(&[(short("01"), body(0)), (int_key(1), body(1))])).unwrap();
    let paths: Vec<_> = entries(&root)
        .unwrap()
        .into_iter()
        .map(|e| e.path)
        .collect();
    assert_eq!(paths, ["01", "1"]);
    assert_eq!(offset_at(&root, "01"), 0);
    assert_eq!(offset_at(&root, "1"), 1);
    // {1: t1} alone: "01", "+1" and "1 " are not its rendering.
    let root = load(&dict(&[(int_key(1), body(1))])).unwrap();
    for seg in ["01", "+1", "1 "] {
        assert!(
            matches!(resolve(&root, seg), Err(Error::Key(m)) if m.contains("missing")),
            "{seg:?}"
        );
    }
    let root = load(&dict(&[(int_key(0), body(1))])).unwrap();
    assert!(matches!(resolve(&root, "-0"), Err(Error::Key(m)) if m.contains("missing")));
    assert!(matches!(resolve(&root, "00"), Err(Error::Key(m)) if m.contains("missing")));
}

#[test]
fn a_str_int_clash_is_refused_only_when_both_sides_hold_a_tensor() {
    let s = short;
    // {"meta": {"1": "a", 1: "b"}, "w": t}: no tensor under the clash, the file lists.
    let meta = dict_body(&[(short("1"), s("a")), (int_key(1), s("b"))]);
    let root = load(&dict(&[(short("meta"), meta), (short("w"), body(2))])).unwrap();
    let paths: Vec<_> = entries(&root)
        .unwrap()
        .into_iter()
        .map(|e| e.path)
        .collect();
    assert_eq!(paths, ["w"]);
    assert_eq!(offset_at(&root, "w"), 2);
    // One side a tensor (or a container holding one), the other data: list and resolve that one.
    let nested = dict_body(&[(short("x"), body(3))]);
    for (str_side, int_side, want) in [
        (body(1), s("b"), ("1", 1)),
        (s("a"), body(1), ("1", 1)),
        (nested.clone(), s("b"), ("1/x", 3)),
        (s("a"), nested.clone(), ("1/x", 3)),
    ] {
        let root = load(&dict(&[(short("1"), str_side), (int_key(1), int_side)])).unwrap();
        let paths: Vec<_> = entries(&root)
            .unwrap()
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert_eq!(paths, [want.0]);
        assert_eq!(offset_at(&root, want.0), want.1);
    }
    // Both sides hold a tensor, at the same or at different paths below: refused by both.
    for (a, b) in [
        (body(1), body(2)),
        (nested.clone(), body(2)),
        (dict_body(&[(short("y"), body(1))]), nested.clone()),
    ] {
        let root = load(&dict(&[(short("1"), a), (int_key(1), b)])).unwrap();
        assert!(matches!(entries(&root), Err(Error::Key(m)) if m.contains("share the path")));
        assert!(matches!(resolve(&root, "1"), Err(Error::Key(m)) if m.contains("share the path")));
    }
}
