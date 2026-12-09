//! A call value a row's build does not read is refused by name, never dropped: for every row of
//! `STAGES` with a build, a planted call value is refused, whether the build reads from the shell
//! alone (`refuse_call_values`) or passes call values to `Args` (which refuses unknown names).

use super::super::sample::args::Args;
use super::super::sample::subject::Meta;
use super::stage_kinds::{STAGES, Source};

const PLANTED: &str = "planted_call_value";

#[test]
fn every_row_with_a_build_refuses_a_call_value_it_does_not_read() {
    let mut shell_rows = Vec::new();
    for r in STAGES {
        let Some(b) = r.build.as_ref() else { continue };
        let text = if b.from == Source::Op {
            shell_rows.push(r.name);
            assert!(
                b.refuse_call_values(std::iter::empty()).is_ok(),
                "{}",
                r.name
            );
            b.refuse_call_values([PLANTED].into_iter())
                .err()
                .map(|e| e.to_string())
        } else {
            let given = vec![(PLANTED.to_owned(), Meta::Int(1))];
            Args::new(b.spec, &given).err().map(|e| e.to_string())
        };
        let text = text.unwrap_or_else(|| panic!("{} drops the call value {PLANTED:?}", r.name));
        assert!(
            text.contains(&format!("has no option {PLANTED:?}")),
            "{}: {text}",
            r.name
        );
        if b.from == Source::Op {
            assert_eq!(
                text,
                format!(
                    "{} has no option {PLANTED:?}; its options are []",
                    b.spec.name
                )
            );
        }
    }
    for name in [
        "Ghosting",
        "Noise",
        "Crop",
        "HardwareUnwarp",
        "CoilWhitening",
    ] {
        assert!(
            shell_rows.contains(&name),
            "{name} is not a shell row: {shell_rows:?}"
        );
    }
}
