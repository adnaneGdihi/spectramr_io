//! The last-axis index of a volume selection at the edges of `usize` and `i64`.

use super::*;

#[test]
fn last_axis_index_of_an_array_at_the_i64_edge() {
    // dims = [2**63]: `last` does not fit i64, and `k + last` must not overflow for k < 0.
    let dims = [1usize << 63];
    let top = (1usize << 63) - 1;
    assert_eq!(select(&dims, Select::Last(0)).unwrap(), (0, 1, vec![]));
    assert_eq!(select(&dims, Select::Last(-1)).unwrap(), (top, 1, vec![]));
    assert_eq!(
        select(&dims, Select::Last(i64::MIN)).unwrap(),
        (0, 1, vec![])
    );
    assert_eq!(
        select(&dims, Select::Last(i64::MIN + 1)).unwrap(),
        (1, 1, vec![])
    );
}

#[test]
fn out_of_range_last_axis_index_still_raises() {
    assert!(matches!(
        select(&[4], Select::Last(4)),
        Err(Error::Index(_))
    ));
    assert!(matches!(
        select(&[4], Select::Last(-5)),
        Err(Error::Index(_))
    ));
    assert_eq!(select(&[4], Select::Last(-4)).unwrap(), (0, 1, vec![]));
}
