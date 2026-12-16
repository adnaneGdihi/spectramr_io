//! `derive_seed` against every row of the Python-generated golden (`tests/goldens/seed_golden.tsv`,
//! written by `gen_seed_golden.py` from `spectramr.core.seeding`).

use super::seed::{Item, derive_seed};

const GOLDEN: &str = include_str!("../../../../tests/goldens/seed_golden.tsv");

fn unhex(h: &str) -> String {
    let bytes: Vec<u8> = (0..h.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&h[i..i + 2], 16).expect("hex"))
        .collect();
    String::from_utf8(bytes).expect("utf-8")
}

enum Owned {
    Dec(String),
    Str(String),
}

impl Owned {
    fn item(&self) -> Item<'_> {
        match self {
            Owned::Dec(t) => Item::Dec(t),
            Owned::Str(s) => Item::Str(s),
        }
    }
}

#[test]
fn every_golden_row_matches_python() {
    let mut checked = 0;
    for line in GOLDEN
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 4, "{line}");
        let want: u64 = f[0].parse().expect("seed");
        let name = unhex(f[2]);
        let items: Vec<Owned> = f[3]
            .split(',')
            .filter(|s| !s.is_empty() && *s != "-")
            .map(|s| match s.split_at(1) {
                ("i", d) => Owned::Dec(d.to_string()),
                ("s", h) => Owned::Str(unhex(h)),
                _ => panic!("bad item {s}"),
            })
            .collect();
        let scope: Vec<Item<'_>> = items.iter().map(Owned::item).collect();
        let got = derive_seed(Item::Dec(f[1]), &name, &scope).expect("derive");
        assert_eq!(got, want, "row: {line}");
        // Roots that fit i128 must hash alike through the integer path.
        if let Ok(r) = f[1].parse::<i128>() {
            assert_eq!(derive_seed(Item::Int(r), &name, &scope).unwrap(), want);
        }
        checked += 1;
    }
    assert!(checked > 1000, "only {checked} golden rows");
}
