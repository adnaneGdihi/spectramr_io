use super::shapes::expand;
use super::*;

pub(crate) fn protocol(n: usize, b_value: f64) -> SpinEchoProtocol {
    SpinEchoProtocol {
        tr_ms: 4000.0,
        te_ms: 90.0,
        matrix: (n, n),
        fov_mm: (224.0, 224.0),
        slice_mm: 5.0,
        dwell_us: 20.0,
        lines: (0..n).collect(),
        dummies: 2,
        b_value,
        b_axis: Axis::X,
        max_grad_mt_m: 40.0,
        max_slew_t_m_s: 150.0,
        pulse_ms: 3.0,
    }
}

#[test]
fn md5_matches_the_rfc_1321_vectors() {
    assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    let long = b"1234567890".repeat(8);
    assert_eq!(md5_hex(&long), "57edf4a22be3c955ac49da2e2107b67a");
}

#[test]
fn a_compressed_shape_expands_on_its_derivative() {
    // Derivative 0.25 four times (two repeats more), then -1, 0: a ramp, a drop and a hold.
    let got = expand(&[0.25, 0.25, 2.0, -1.0, 0.0], 6).unwrap();
    assert_eq!(got, [0.25, 0.5, 0.75, 1.0, 0.0, 0.0]);
    assert_eq!(expand(&[5.0, 6.0], 2).unwrap(), [5.0, 6.0]);
    assert!(expand(&[0.25, 0.25, 2.0], 6).is_none());
    assert!(expand(&[0.25, 0.25, 1e12], 6).is_none());
}

#[test]
fn a_written_file_reads_back_with_the_requested_b_and_echo() {
    let text = write_spin_echo(&protocol(8, 1000.0)).unwrap();
    let seq = read(text.as_bytes()).unwrap();
    assert_eq!(seq.signature, Signature::Verified);
    let t = timeline(&seq).unwrap();
    assert_eq!((t.excitations.len(), t.adcs.len()), (10, 8));
    for a in &t.adcs {
        assert!(
            (a.te_s - 0.09).abs() < 1e-9 && (a.b - 1000.0).abs() < 5.0,
            "{}",
            a.b
        );
        assert!(a.k[4][0].abs() < 1e-2);
    }
    // Repetitions of equal timing give equal bits.
    assert_eq!(
        t.excitations[0].tr_s.to_bits(),
        t.excitations[9].tr_s.to_bits()
    );
}

#[test]
fn a_kept_lobe_writes_what_a_solved_one_does() {
    let mut p = protocol(8, 700.0);
    let first = write_spin_echo(&p).unwrap();
    assert_eq!(first, write_spin_echo(&p).unwrap());
    // Other lines share the lobe; another b-value does not.
    p.lines.truncate(4);
    let few = write_spin_echo(&p).unwrap();
    assert_ne!(first, few);
    p.b_value = 350.0;
    let b = |text: &str| timeline(&read(text.as_bytes()).unwrap()).unwrap().adcs[0].b;
    assert!((b(&few) - 700.0).abs() < 1.0);
    assert!((b(&write_spin_echo(&p).unwrap()) - 350.0).abs() < 1.0);
}
