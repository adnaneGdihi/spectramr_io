//! Reference cycles built through the memo are refused at insertion, so refcounting never leaks
//! them. The nesting bound is the listing's (`pt_list::MAX_DEPTH`), not the build's.

use super::error::Error;
use super::pt_pickle::load;

fn refused_as_cycle(d: &[u8]) -> bool {
    matches!(load(d), Err(Error::Value(m)) if m.contains("cycle"))
}

/// `[L]` where `L` appends itself: `]` `q0` (memo L) `h0` (push L) `a`.
#[test]
fn a_list_that_appends_itself_is_refused_as_a_cycle() {
    assert!(refused_as_cycle(b"\x80\x02]q\x00h\x00a."));
}

/// A dict that stores itself under a key: `}` `q0` `h0` `K1` `h0` `s`.
#[test]
fn a_dict_that_stores_itself_is_refused_as_a_cycle() {
    assert!(refused_as_cycle(b"\x80\x02}q\x00h\x00K\x01h\x00s."));
}

/// A cycle that closes through a tuple: `L` holds `(L,)` and `L` is the target of APPEND.
#[test]
fn a_cycle_through_a_tuple_is_refused() {
    // `]` `q0` `h0` TUPLE1 (`\x85`) `a`: the tuple holds L, and L takes the tuple.
    assert!(refused_as_cycle(b"\x80\x02]q\x00h\x00\x85a."));
}

/// A cycle closed through a container that was inserted earlier: A takes B, then B takes A.
#[test]
fn a_cycle_closed_through_an_earlier_insert_is_refused() {
    // `]q0` A, `]q1` B, `a` (A takes B), `h1` B, `h0` A, `a` (B takes A).
    assert!(refused_as_cycle(b"\x80\x02]q\x00]q\x01ah\x01h\x00a."));
}

/// Shared but acyclic: `L` holds `N` three times (`]` `q0` `]` `q1` `a`, then `(` `h1` `h1` `e`). Accepted, so the check does not refuse sharing.
#[test]
fn a_shared_container_without_a_cycle_is_accepted() {
    assert!(load(b"\x80\x02]q\x00]q\x01a(h\x01h\x01e.").is_ok());
}
