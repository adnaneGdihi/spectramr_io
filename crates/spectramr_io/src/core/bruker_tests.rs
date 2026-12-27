use super::super::dtype::DType;
use super::super::reader::Attr;
use super::*;
use std::fs;

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str, acqp: &str, method: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("bruker_{name}_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join("acqp"), acqp).unwrap();
    fs::write(d.join("method"), method).unwrap();
    Dir(d)
}

/// 2 echoes per train, 3 slices, 4 lines, 2 repetitions: 24 scans of 2 channels x 3 samples.
const ACQP: &str = "##$ACQ_dim=2\n##$ACQ_size=( 2 )\n6 4\n##$ACQ_phase_factor=2\n##$NI=3\n\
##$NSLICES=3\n##$NR=2\n##$ACQ_obj_order=( 3 )\n0 2 1\n##$BYTORDA=big\n\
##$GO_raw_data_format=GO_16BIT_SGN_INT\n##$GO_block_size=Standard_KBlock_Format\n";
const METHOD: &str = "##$PVM_EncNReceivers=2\n##$PVM_EncSteps1=( 4 )\n-2 0 -1 1\n";

fn fid_bytes() -> Vec<u8> {
    let mut b = vec![0u8; 24 * 1024];
    for scan in 0..24 {
        for i in 0..12 {
            let v = (scan * 12 + i) as i16 - 100;
            b[scan * 1024 + 2 * i..][..2].copy_from_slice(&v.to_be_bytes());
        }
    }
    b
}

fn read(path: &Path, sel: &Selector) -> Result<(Vec<f32>, Vec<usize>, Attrs)> {
    let r = Bruker::open(path, sel)?;
    let l = r.layout();
    let attrs = r.attrs()?;
    let mut out = vec![0u8; l.nbytes()?];
    r.read_into(&mut out)?;
    let v = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c));
    Ok((v.collect(), l.shape, attrs))
}

fn u32s(attrs: &Attrs, key: &str) -> Vec<u32> {
    match &attrs.iter().find(|(k, _)| k == key).unwrap().1 {
        Attr::Array(DType::U32, _, b) => {
            let (c, _) = b.as_chunks::<4>();
            c.iter().map(|&c| u32::from_ne_bytes(c)).collect()
        }
        other => panic!("{key}: {other:?}"),
    }
}

#[test]
fn padded_big_endian_scans_and_their_order() {
    let d = dir("order", ACQP, METHOD);
    fs::write(d.0.join("fid"), fid_bytes()).unwrap();
    let (v, shape, attrs) = read(&d.0, &Selector::all()).unwrap();
    assert_eq!(shape, [24, 2, 3]);
    assert!(v.iter().enumerate().all(|(i, &x)| x == i as f32 - 100.0));
    // The first train holds steps -2 and 0 of slice 0, the next one the same of slice 2.
    assert_eq!(
        u32s(&attrs, "kspace_encode_step_1")[..8],
        [0, 2, 0, 2, 0, 2, 1, 3]
    );
    assert_eq!(u32s(&attrs, "slice")[..8], [0, 0, 2, 2, 1, 1, 0, 0]);
    let rep = u32s(&attrs, "repetition");
    assert!(rep[..12].iter().all(|&r| r == 0) && rep[12..].iter().all(|&r| r == 1));
}

#[test]
fn a_cut_or_overlong_fid_raises() {
    let d = dir("cut", ACQP, METHOD);
    let whole = fid_bytes();
    for n in [0, 23 * 1024, whole.len() - 1] {
        fs::write(d.0.join("fid"), &whole[..n]).unwrap();
        let e = Bruker::open(&d.0, &Selector::all()).err().unwrap();
        assert!(e.to_string().contains("declares 24 scans"), "{e}");
    }
}

#[test]
fn hostile_sizes_raise_before_any_allocation() {
    for (from, to) in [
        ("6 4", "9223372036854775806 4"),
        ("6 4", "6 9223372036854775807"),
        ("6 4", "-6 4"),
        ("6 4", "5 4"),
        ("##$NR=2", "##$NR=9223372036854775807"),
        ("##$NI=3", "##$NI=0"),
        ("BYTORDA=big", "BYTORDA=middle"),
        ("GO_16BIT_SGN_INT", "GO_24BIT"),
        ("Standard_KBlock_Format", "Other"),
    ] {
        let d = dir("hostile", &ACQP.replace(from, to), METHOD);
        fs::write(d.0.join("fid"), fid_bytes()).unwrap();
        assert!(Bruker::open(&d.0, &Selector::all()).is_err(), "{to}");
    }
}
