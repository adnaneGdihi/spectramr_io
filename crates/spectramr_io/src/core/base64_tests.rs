use super::*;

#[test]
fn decodes_every_padding_length() {
    assert_eq!(decode(b"").unwrap(), b"");
    assert_eq!(decode(b"Zg==").unwrap(), b"f");
    assert_eq!(decode(b"Zm8=").unwrap(), b"fo");
    assert_eq!(decode(b"Zm9v").unwrap(), b"foo");
    assert_eq!(decode(b"Zm9vYg==").unwrap(), b"foob");
}

#[test]
fn whitespace_is_skipped_anywhere() {
    assert_eq!(decode(b" Zm\n9v\r\n\tYg =\n=").unwrap(), b"foob");
}

#[test]
fn the_whole_alphabet_round_trips() {
    let raw: Vec<u8> = (0..=255u8).collect();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = Vec::new();
    for g in raw.chunks(3) {
        let n = g.len();
        let w = (u32::from(g[0]) << 16)
            | (u32::from(*g.get(1).unwrap_or(&0)) << 8)
            | u32::from(*g.get(2).unwrap_or(&0));
        for k in 0..4 {
            text.push(if k <= n {
                alphabet[(w >> (18 - 6 * k) & 63) as usize]
            } else {
                b'='
            });
        }
    }
    assert_eq!(decode(&text).unwrap(), raw);
}

#[test]
fn bad_input_raises() {
    for bad in [
        &b"Zm9"[..],
        b"Zm9v=",
        b"Z===",
        b"Zm=v",
        b"Zm9v!",
        b"Zg=",
        b"Zm9vY",
    ] {
        assert!(decode(bad).is_err(), "{:?}", String::from_utf8_lossy(bad));
    }
}
