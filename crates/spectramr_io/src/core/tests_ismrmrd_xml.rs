//! Characterization of `leaves()`: what the header scanner returns on ordinary and odd XML.
use super::*;

fn lv(xml: &str) -> Vec<(String, String, usize)> {
    leaves(xml).unwrap()
}

fn row(p: &str, t: &str, e: usize) -> (String, String, usize) {
    (p.into(), t.into(), e)
}

#[test]
fn attributes_do_not_change_the_leaves() {
    let got = lv("<h a=\"1\" b='x'><encoding k=\"v\"><x>1</x></encoding></h>");
    assert_eq!(got, [row("h/encoding/x", "1", 1)]);
    let got = lv("<h a=\"x>y\"><t>1</t></h>");
    assert_eq!(got, [row("h/t", "1", 0)]);
}

#[test]
fn cdata_and_comments_join_the_text() {
    assert_eq!(
        lv("<r><t><![CDATA[a < b]]></t></r>"),
        [row("r/t", "a < b", 0)]
    );
    assert_eq!(lv("<r><t>1<!-- c -->2</t></r>"), [row("r/t", "12", 0)]);
    assert_eq!(
        lv("<?xml version='1.0'?><!-- c --><r><t>1</t></r>"),
        [row("r/t", "1", 0)]
    );
}

#[test]
fn doctype_without_a_subset_is_skipped() {
    let got = lv("<!DOCTYPE r SYSTEM \"r.dtd\"><r><t>1</t></r>");
    assert_eq!(got, [row("r/t", "1", 0)]);
}

#[test]
fn empty_and_self_closing_elements() {
    assert_eq!(lv("<r><a></a></r>"), [row("r/a", "", 0)]);
    assert_eq!(lv("<r><e/><t>1</t></r>"), [row("r/t", "1", 0)]);
    assert_eq!(lv("<a>x<b/></a>"), []);
    assert_eq!(lv("<a>x<b>1</b>y</a>"), [row("a/b", "1", 0)]);
    assert_eq!(lv("<r><t>  x \n</t ></r>"), [row("r/t", "x", 0)]);
}

#[test]
fn repeated_tags_keep_document_order() {
    let got = lv("<r><TR>1</TR><TR>2</TR></r>");
    assert_eq!(got, [row("r/TR", "1", 0), row("r/TR", "2", 0)]);
}

#[test]
fn encoding_ordinal_counts_direct_children_of_the_root_only() {
    let x = "<r><encoding/><t>0</t><encoding><x>2</x><encoding><y>3</y></encoding></encoding></r>";
    let got = lv(x);
    assert_eq!(
        got,
        [
            row("r/t", "0", 1),
            row("r/encoding/x", "2", 2),
            row("r/encoding/encoding/y", "3", 2)
        ]
    );
}

#[test]
fn prefixes_are_dropped_from_paths() {
    let got = lv("<ns:r xmlns:ns='u'><ns:t>1</ns:t></ns:r>");
    assert_eq!(got, [row("r/t", "1", 0)]);
}

#[test]
fn predefined_entities_decode() {
    let got = lv("<r><t>a&amp;b&lt;c&quot;d&apos;e&gt;</t><u>&amp;lt;</u></r>");
    assert_eq!(got, [row("r/t", "a&b<c\"d'e>", 0), row("r/u", "&lt;", 0)]);
}

#[test]
fn malformed_input_raises() {
    let deep = format!("{}{}", "<a>".repeat(257), "</a>".repeat(257));
    for x in [
        "<r><a></b></r>",
        "<r>",
        "</r>",
        "<>",
        "<r><!-- open</r>",
        "<r><t><![CDATA[ open</t></r>",
        "<r",
        "<r><t>1</t></r><x>",
        deep.as_str(),
    ] {
        assert!(leaves(x).is_err(), "{x}");
    }
}

#[test]
fn numeric_references_decode() {
    assert_eq!(lv("<r><t>&#38;&#x26;&#65;</t></r>")[0].1, "&&A");
    assert_eq!(lv("<r><t>&#38;lt;</t></r>")[0].1, "&lt;");
}

#[test]
fn an_unknown_entity_raises_naming_it_and_the_offset() {
    for (x, named) in [
        ("<r><t>a&foo;b</t></r>", "&foo;"),
        ("<r><t>&#xZZ;</t></r>", "&#xZZ;"),
        ("<r><t>a & b</t></r>", "without ';'"),
    ] {
        let e = leaves(x).unwrap_err().to_string();
        assert!(e.contains(named) && e.contains("at byte"), "{x}: {e}");
    }
}

/// Differences from the scanner this replaces that are not entity handling: the strict scanner
/// reads CDATA literally and refuses a DOCTYPE subset and an unquoted attribute.
#[test]
fn the_remaining_strict_readings() {
    assert_eq!(lv("<r><t><![CDATA[&amp;]]></t></r>")[0].1, "&amp;");
    for x in [
        "<!DOCTYPE r [<!ENTITY e 'x'>]><r><t>1</t></r>",
        "<r a=1><t>1</t></r>",
    ] {
        assert!(leaves(x).is_err(), "{x}");
    }
}

const HEADER: &str = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
<ismrmrdHeader xmlns=\"http://www.ismrm.org/ISMRMRD\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"http://www.ismrm.org/ISMRMRD ismrmrd.xsd\">\n\
\t<version>4</version>\n\t<subjectInformation><patientName></patientName></subjectInformation>\n\
\t<acquisitionSystemInformation><systemFieldStrength_T>6.98</systemFieldStrength_T></acquisitionSystemInformation>\n\
\t<encoding><encodedSpace><matrixSize><x>31644</x><y>1</y><z>1</z></matrixSize>\
<fieldOfView_mm><x>190</x><y>230</y><z>2</z></fieldOfView_mm></encodedSpace>\
<reconSpace><matrixSize><x>240</x><y>292</y><z>1</z></matrixSize>\
<fieldOfView_mm><x>190</x><y>230</y><z>2</z></fieldOfView_mm></reconSpace>\
<encodingLimits><slice><minimum>0</minimum><maximum>3</maximum><center>2</center></slice></encodingLimits>\
<trajectory>spiral</trajectory><trajectoryDescription><identifier>x</identifier>\
<userParameterString><name>kBasisType</name><value>RotatedToSubjectSliceGeometry</value></userParameterString>\
</trajectoryDescription></encoding>\n\
\t<sequenceParameters><TR>1000</TR><TE>25</TE><flipAngle_deg>80</flipAngle_deg></sequenceParameters>\n\
</ismrmrdHeader>";

#[test]
fn a_real_shaped_header_reads_the_same_scalars() {
    use super::super::ismrmrd_matrix::{first_encoded_matrix, first_recon_space, k_columns};
    let a = header_attrs(HEADER, 0).unwrap();
    let get = |k: &str| {
        a.iter()
            .find(|(n, _)| n == k)
            .map(|(_, v)| v.clone())
            .unwrap()
    };
    assert_eq!(get("n_encodings"), Attr::Int(1));
    assert_eq!(get("trajectory"), Attr::from("spiral"));
    assert_eq!(get("system_field_strength_T"), Attr::Float(6.98));
    assert_eq!(get("TR"), Attr::List(vec![Attr::Float(1000.0)]));
    assert_eq!(first_encoded_matrix(HEADER).unwrap(), Some([31644, 1, 1]));
    assert_eq!(
        first_recon_space(HEADER).unwrap().unwrap().matrix,
        (240, 292)
    );
    assert_eq!(k_columns(HEADER, 2).unwrap(), ([0, 1], true));
}
