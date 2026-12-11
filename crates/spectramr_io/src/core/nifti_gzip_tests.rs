use super::*;
use std::io::Write;

fn gz_file(tag: &str, members: &[&[u8]], tail: &[u8]) -> (std::path::PathBuf, File) {
    let p = std::env::temp_dir().join(format!("spectramr_gz_{tag}_{}", std::process::id()));
    let mut raw = Vec::new();
    for m in members {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        e.write_all(m).unwrap();
        raw.extend(e.finish().unwrap());
    }
    raw.extend_from_slice(tail);
    std::fs::write(&p, &raw).unwrap();
    let f = File::open(&p).unwrap();
    (p, f)
}

#[test]
fn one_shot_inflate_matches_the_stream_or_declines() {
    let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
    let (p, f) = gz_file("exact", &[&data[..100_000], &data[100_000..]], &[]);
    assert_eq!(
        inflate_exact(&f, data.len()).unwrap().as_deref(),
        Some(&data[..])
    );
    // A shorter declared end is the streaming path's to read.
    assert_eq!(inflate_exact(&f, data.len() - 1).unwrap(), None);
    std::fs::remove_file(&p).unwrap();
    let (p, f) = gz_file("garbage", &[&data], &[1, 2, 3, 0, 0, 0, 0]);
    assert_eq!(inflate_exact(&f, data.len()).unwrap(), None);
    std::fs::remove_file(&p).unwrap();
}
