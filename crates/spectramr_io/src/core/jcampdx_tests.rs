use super::*;

fn parse(s: &str) -> Params {
    Params::parse("acqp", s).unwrap()
}

const TEXT: &str = "##TITLE=Parameter List, ParaVision 6.0.1\n\
$$ a comment\n\
##$NI=4\n\
##$ACQ_size=( 2 )\n6144 \n4\n\
##$D=( 5 )\n0.2 @3*(1e-06) 5\n\
##$ACQ_sw_version=( 65 )\n<PV 6.\n0.1>\n\
##$ACQ_jobs=( 2 )\n(0, 1, <a, b)>, (3, 4)) (512, 4, <\\>, 9)\n\
##$ACQ_abs_time=(1587214795, 174, 120)\n\
##$ACQ_slice_orient=Arbitrary_Oblique\n\
##$Empty=( 0 )\n\
##END=\n";

#[test]
fn reads_each_kind_of_value() {
    let p = parse(TEXT);
    assert_eq!(p.int("NI").unwrap(), Some(4));
    assert_eq!(p.dims("ACQ_size"), [2]);
    assert_eq!(p.ints("ACQ_size").unwrap().unwrap(), [6144, 4]);
    assert_eq!(
        p.floats("D").unwrap().unwrap(),
        [0.2, 1e-6, 1e-6, 1e-6, 5.0]
    );
    assert_eq!(p.string("ACQ_sw_version").unwrap().unwrap(), "PV 6.0.1");
    let jobs = p.structs("ACQ_jobs").unwrap().unwrap();
    assert_eq!(jobs[0], ["0", "1", "a, b)", "(3, 4)"]);
    assert_eq!(jobs[1], ["512", "4", "\\", "9"]);
    assert_eq!(p.dims("ACQ_abs_time"), Vec::<usize>::new());
    assert_eq!(p.structs("ACQ_abs_time").unwrap().unwrap()[0][1], "174");
    assert_eq!(
        p.string("ACQ_slice_orient").unwrap().unwrap(),
        "Arbitrary_Oblique"
    );
    assert_eq!(p.ints("Empty").unwrap().unwrap(), Vec::<i64>::new());
    assert_eq!(p.ints("absent").unwrap(), None);
}

#[test]
fn a_run_cannot_expand_past_the_bound() {
    for v in [
        "@99999999999*(0)",
        "@99999999999999999999999999*(0)",
        "@3000*(@3000*(1 2))",
        "@2*(@2*(@2*(@2*(@2*(@2*(@2*(@2*(@2*(1)))))))))",
    ] {
        let e = parse(&format!("##$X=( 9 )\n{v}\n"))
            .values("X")
            .unwrap_err();
        assert!(matches!(e, Error::Value(_)), "{v}: {e}");
    }
    let p = parse("##$X=( 9 )\n@99999999999*() 1 @0*(5) @4*( )\n");
    assert_eq!(p.ints("X").unwrap().unwrap(), [1]);
}

#[test]
fn malformed_values_raise() {
    let p =
        parse("##$A=( 1 )\n<open\n##$B=( 1 )\n(1, 2\n##$C=x\n##$D=@3*(1\n##$E=)\n##$F=(<a, 1)\n");
    for k in ["A", "B", "D", "F"] {
        assert!(p.values(k).is_err(), "{k}");
    }
    assert!(p.ints("C").is_err() && p.floats("C").is_err() && p.structs("C").is_err());
    assert!(p.structs("E").is_err());
    assert!(Params::parse("acqp", "\u{0}\u{1}binary").is_err());
}

#[test]
fn an_absent_file_is_none() {
    assert!(
        Params::read(Path::new("/nonexistent/acqp"))
            .unwrap()
            .is_none()
    );
}
