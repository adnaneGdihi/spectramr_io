use super::*;

#[test]
fn grid_walks_c_order_inclusive() {
    let g: Vec<Vec<u64>> = grid(&[1, 0], &[2, 1]).collect();
    assert_eq!(g, vec![vec![1, 0], vec![1, 1], vec![2, 0], vec![2, 1]]);
    assert_eq!(grid(&[3], &[3]).count(), 1);
}

#[test]
fn a_chunk_is_whole_only_when_used_entirely_and_contiguous_in_the_output() {
    // Chunks (2, 4) of a selection rows 0..4, cols 0..4: each chunk is a contiguous output run.
    let b = chunk_box(&[1, 0], &[2, 4], &[0, 0], &[4, 4]);
    assert!(b.whole);
    assert_eq!((b.origin, b.dst_o), (vec![2, 0], vec![2, 0]));
    // Cols 0..8 with chunks (2, 4): a chunk's rows are not adjacent in the output.
    assert!(!chunk_box(&[0, 1], &[2, 4], &[0, 0], &[4, 8]).whole);
    // One row of a (1, 4) chunk inside cols 0..8 is contiguous.
    assert!(chunk_box(&[0, 1], &[1, 4], &[0, 0], &[4, 8]).whole);
    // Partly selected.
    let p = chunk_box(&[0, 0], &[2, 4], &[1, 1], &[3, 3]);
    assert!(!p.whole);
    assert_eq!((p.src_o, p.ext), (vec![1, 1], vec![1, 3]));
}
