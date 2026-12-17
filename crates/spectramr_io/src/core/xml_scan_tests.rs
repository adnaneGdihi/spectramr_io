use super::*;

fn events(s: &str) -> Vec<String> {
    Scanner::new(s)
        .map(|e| match e.unwrap() {
            Event::Start { name, attrs, empty } => {
                let a: Vec<String> = attrs.0.iter().map(|(k, v)| format!("{k}={v}")).collect();
                format!("<{name} {}{}>", a.join(","), if empty { "/" } else { "" })
            }
            Event::End(n) => format!("</{n}>"),
            Event::Text(t) => format!("T:{t}"),
        })
        .collect()
}

#[test]
fn attributes_in_either_quote_with_any_spacing() {
    let got = events("<A  x = \"1\" y='b&amp;c' z=\"a>b\"/><B k='v'>t</B>");
    assert_eq!(got, ["<A x=1,y=b&c,z=a>b/>", "<B k=v>", "T:t", "</B>"]);
}

#[test]
fn comments_prolog_doctype_and_cdata() {
    let s =
        "<?xml version='1.0'?><!DOCTYPE G SYSTEM \"g.dtd\"><!-- <x> --><D><![CDATA[1 < 2]]></D>";
    assert_eq!(events(s), ["<D >", "T:1 < 2", "</D>"]);
}

#[test]
fn numeric_character_references() {
    assert_eq!(events("<A a='&#65;&#x42;'/>"), ["<A a=AB/>"]);
}

#[test]
fn malformed_input_raises() {
    for s in [
        "<A x=1>",
        "<A x='1>",
        "<A x>",
        "<A",
        "<!-- open",
        "<![CDATA[ open",
        "</A",
        "<A x='&bogus;'/>",
        "<A x='&#xZZ;'/>",
        "<!DOCTYPE g [<!ENTITY e 'x'>]><A/>",
    ] {
        let r: Result<Vec<_>> = Scanner::new(s).collect();
        assert!(r.is_err(), "{s}");
    }
}
