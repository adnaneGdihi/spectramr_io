use super::super::super::nifti_data::Want;
use super::super::super::select::Ax;
use super::super::super::volume_gather::Pick;
use super::*;
use libdeflater::{CompressionLvl, Compressor};

const DIMS: [usize; 3] = [3, 4, 5];

/// A 3x4x5 int16 volume whose value is its element index, plain and gzipped, scaled by `slope`.
fn files(tag: &str, slope: f32, inter: f32) -> Vec<std::path::PathBuf> {
    let h = header1(&[3, 4, 5], 4, false, |h, be| {
        set_f32(h, 112, slope, be);
        set_f32(h, 116, inter, be);
    });
    let data: Vec<u8> = (0..60i16).flat_map(i16::to_le_bytes).collect();
    let file = [h, data].concat();
    let dir = std::env::temp_dir().join(format!("nifti_sel_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("v.nii");
    std::fs::write(&raw, &file).unwrap();
    let mut gz = Compressor::new(CompressionLvl::new(1).unwrap());
    let mut z = vec![0u8; gz.gzip_compress_bound(file.len())];
    let n = gz.gzip_compress(&file, &mut z).unwrap();
    let zp = dir.join("v.nii.gz");
    std::fs::write(&zp, &z[..n]).unwrap();
    vec![raw, zp]
}

fn read(p: &std::path::Path, items: &[Ax], want: Want) -> Result<(Vec<usize>, Vec<u8>)> {
    let sel = Pick::Index(items.to_vec());
    let o = open(read_input(p, &sel)?, &sel)?.with_want(want)?;
    let size = o.out_dtype().size();
    let mut out = vec![0u8; o.n_elems * size];
    let shape = o.out_shape.clone();
    // `convert` casts the buffer to its element type, so give it an 8-aligned one.
    let mut store = vec![0u64; out.len().div_ceil(8)];
    // SAFETY: `store` is plain integers; the view covers `out.len()` of its bytes.
    let view =
        unsafe { std::slice::from_raw_parts_mut(store.as_mut_ptr().cast::<u8>(), out.len()) };
    o.fill(view)?;
    out.copy_from_slice(view);
    Ok((shape, out))
}

#[test]
fn a_general_selection_reads_the_same_values_plain_and_gzipped() {
    let sl = |a, b, c| Ax::Slice(a, b, c);
    let items = [
        sl(None, None, Some(2)),
        Ax::Int(-1),
        sl(Some(4), None, Some(-2)),
    ];
    let want: Vec<i16> = [4usize, 2, 0]
        .iter()
        .flat_map(|&z| [0usize, 2].map(move |x| (x + DIMS[0] * (3 + DIMS[1] * z)) as i16))
        .collect();
    for p in files("gen", 1.0, 0.0) {
        let (shape, bytes) = read(&p, &items, Want::Native).unwrap();
        assert_eq!(shape, vec![2, 3]);
        let got: Vec<i16> = bytes
            .chunks(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, want);
    }
}

#[test]
fn a_scaled_gather_converts_only_the_selected_values() {
    let items = [Ax::Int(1), Ax::Ellipsis, Ax::Int(2)];
    for p in files("scaled", 0.5, -1.0) {
        for (want, size) in [(Want::Native, 4), (Want::F32, 4), (Want::F64, 8)] {
            let (shape, bytes) = read(&p, &items, want).unwrap();
            assert_eq!(shape, vec![4]);
            let at = |k: usize| f64::from((1 + 3 * k + 12 * 2) as i16) * 0.5 - 1.0;
            for k in 0..4 {
                let c = &bytes[k * size..(k + 1) * size];
                let v = if size == 4 {
                    f64::from(f32::from_le_bytes(c.try_into().unwrap()))
                } else {
                    f64::from_le_bytes(c.try_into().unwrap())
                };
                assert_eq!(v, at(k));
            }
        }
    }
}

#[test]
fn out_of_range_raises_and_a_float_request_refuses_complex() {
    for p in files("err", 1.0, 0.0) {
        let e = read(&p, &[Ax::Int(3)], Want::Native).err().unwrap();
        assert!(matches!(e, Error::Index(_)), "{e}");
    }
    let h = header1(&[1], 32, false, |_, _| ());
    let mut file = h;
    file.extend([0u8; 8]);
    let path = std::env::temp_dir().join(format!("nifti_sel_c_{}.nii", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let o: Opened = open(read_input(&path, Select::All).unwrap(), Select::All).unwrap();
    assert!(matches!(o.with_want(Want::F32), Err(Error::Value(_))));
}
