//! `skip_forward` discards exactly the bytes it is asked to, and reports a short stream by count.

use super::body::skip_forward;
use std::io::{Cursor, Read};

#[test]
fn skips_the_requested_bytes_and_leaves_the_rest() {
    let mut r = Cursor::new((0..10u8).collect::<Vec<_>>());
    assert_eq!(skip_forward(&mut r, 4).unwrap(), 4);
    let mut rest = Vec::new();
    r.read_to_end(&mut rest).unwrap();
    assert_eq!(rest, (4..10u8).collect::<Vec<_>>());
}

#[test]
fn a_short_stream_returns_the_short_count() {
    let mut r = Cursor::new(vec![0u8; 3]);
    assert_eq!(skip_forward(&mut r, 8).unwrap(), 3);
}

#[test]
fn zero_skip_reads_nothing() {
    let mut r = Cursor::new(vec![1u8, 2, 3]);
    assert_eq!(skip_forward(&mut r, 0).unwrap(), 0);
    assert_eq!(r.position(), 0);
}
