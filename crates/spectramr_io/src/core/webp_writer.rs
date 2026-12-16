//! WebP encoding of 8-bit grey, RGB and RGBA images in pure Rust: lossless VP8L (`image-webp`) and
//! lossy VP8 (`webp-lossy`). Pillow's defaults are kept (`quality=80`, `method=4`). Lossy output is
//! not libwebp's bit for bit; the comparison and its bounds are in `tests/test_webp.py`.

/// Pillow's `quality` default for lossy WebP.
pub const DEFAULT_QUALITY: f32 = 80.0;
/// Pillow's `method` default.
pub const DEFAULT_METHOD: u8 = 4;

/// How to encode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Lossless,
    Lossy { quality: f32, method: u8 },
}

/// A checked [`Mode`]: `quality`/`method` belong to the lossy encoder only.
pub fn mode(lossless: bool, quality: Option<f64>, method: Option<i64>) -> Result<Mode, String> {
    if lossless {
        if quality.is_some() || method.is_some() {
            return Err("quality and method have no effect on lossless WebP; pass neither".into());
        }
        return Ok(Mode::Lossless);
    }
    let quality = quality.unwrap_or(f64::from(DEFAULT_QUALITY));
    if !(0.0..=100.0).contains(&quality) {
        return Err(format!("quality must be in 0..=100, got {quality}"));
    }
    let method = method.unwrap_or(i64::from(DEFAULT_METHOD));
    let method = u8::try_from(method)
        .ok()
        .filter(|m| *m <= 6)
        .ok_or_else(|| format!("method must be in 0..=6, got {method}"))?;
    Ok(Mode::Lossy {
        quality: quality as f32,
        method,
    })
}

fn dims(w: usize, h: usize) -> Result<(u32, u32), String> {
    match (u32::try_from(w), u32::try_from(h)) {
        (Ok(w), Ok(h)) if (1..=16383).contains(&w) && (1..=16383).contains(&h) => Ok((w, h)),
        _ => Err(format!("WebP images are 1..=16383 per side, got {w}x{h}")),
    }
}

/// WebP bytes of `(h, w, c)` uint8 pixels (size passed as `(w, h, c)`), `c` in 1, 3, 4.
pub fn encode(px: &[u8], (w, h, c): (usize, usize, usize), mode: Mode) -> Result<Vec<u8>, String> {
    let (wi, hi) = dims(w, h)?;
    if px.len() != w * h * c {
        return Err(format!("{} pixel values for a {h}x{w}x{c} image", px.len()));
    }
    match mode {
        Mode::Lossless => {
            let color = match c {
                1 => image_webp::ColorType::L8,
                3 => image_webp::ColorType::Rgb8,
                4 => image_webp::ColorType::Rgba8,
                _ => return Err(format!("channels must be 1, 3 or 4, got {c}")),
            };
            let mut out = Vec::new();
            image_webp::WebPEncoder::new(&mut out)
                .encode(px, wi, hi, color)
                .map_err(|e| e.to_string())?;
            Ok(out)
        }
        Mode::Lossy { quality, method } => {
            let mut cfg = webp_lossy::Config::new(quality);
            cfg.method = method;
            let enc = webp_lossy::Encoder::new(cfg);
            let r = match c {
                // Pillow converts grey to RGB before the lossy encoder, so the chroma is flat.
                1 => enc.encode_rgb(
                    wi,
                    hi,
                    &px.iter().flat_map(|&v| [v, v, v]).collect::<Vec<u8>>(),
                ),
                3 => enc.encode_rgb(wi, hi, px),
                4 => enc.encode_rgba(wi, hi, px),
                _ => return Err(format!("channels must be 1, 3 or 4, got {c}")),
            };
            r.map_err(|e| e.to_string())
        }
    }
}

/// `(width, height, channels)` for (H, W), (H, W, 1), (H, W, 3) or (H, W, 4).
pub fn layout(shape: &[usize]) -> Result<(usize, usize, usize), String> {
    match *shape {
        [h, w] => Ok((w, h, 1)),
        [h, w, c @ (1 | 3 | 4)] => Ok((w, h, c)),
        _ => Err(format!(
            "array must be (H, W) or (H, W, 1|3|4), got {shape:?}"
        )),
    }
}

#[cfg(test)]
#[path = "webp_writer_tests.rs"]
mod tests;
