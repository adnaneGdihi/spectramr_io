//! `header_fields` on an M4Raw-shaped header (prefixed namespace), a bare one and the refusals.
use super::*;

const M4RAW: &str = r#"<ns0:ismrmrdHeader xmlns:ns0="http://www.ismrm.org/ISMRMRD">
 <ns0:measurementInformation><ns0:patientPosition>HFS</ns0:patientPosition>
  <ns0:protocolName>T1_SE_5mm_TRS</ns0:protocolName></ns0:measurementInformation>
 <ns0:acquisitionSystemInformation><ns0:systemVendor> XinGaoYi Co.,Ltd.</ns0:systemVendor>
  <ns0:systemFieldStrength_T>0.3</ns0:systemFieldStrength_T>
  <ns0:receiverChannels>4</ns0:receiverChannels></ns0:acquisitionSystemInformation>
 <ns0:encoding>
  <ns0:encodedSpace><ns0:matrixSize><ns0:x>256</ns0:x><ns0:y>256</ns0:y><ns0:z>1</ns0:z></ns0:matrixSize>
   <ns0:fieldOfView_mm><ns0:x>240.0</ns0:x><ns0:y>240.0</ns0:y><ns0:z>5.0</ns0:z></ns0:fieldOfView_mm></ns0:encodedSpace>
  <ns0:reconSpace><ns0:matrixSize><ns0:x>128</ns0:x><ns0:y>128</ns0:y><ns0:z>1</ns0:z></ns0:matrixSize></ns0:reconSpace>
  <ns0:spacingBetweenSlices>6.0</ns0:spacingBetweenSlices><ns0:sliceThickness>5.0</ns0:sliceThickness>
  <ns0:trajectory>cartesian</ns0:trajectory>
  <ns0:encodingLimits><ns0:kspace_encoding_step_1><ns0:minimum>0</ns0:minimum><ns0:maximum>195</ns0:maximum><ns0:center>97</ns0:center></ns0:kspace_encoding_step_1></ns0:encodingLimits>
 </ns0:encoding>
 <ns0:sequenceParameters><ns0:TR>500.0</ns0:TR><ns0:TE>18.4</ns0:TE><ns0:echo_train_length>1</ns0:echo_train_length>
  <ns0:TI>0.0</ns0:TI><ns0:flipAngle_deg>180.0</ns0:flipAngle_deg><ns0:sequence_type>SpinEcho_TRA</ns0:sequence_type>
  <ns0:echo_spacing>N/A</ns0:echo_spacing></ns0:sequenceParameters>
 <ns0:userParameters>
  <ns0:userParameterDouble><ns0:name>Other</ns0:name><ns0:value>1</ns0:value></ns0:userParameterDouble>
  <ns0:userParameterDouble><ns0:name>PixelBandwidth</ns0:name><ns0:value>260.5</ns0:value></ns0:userParameterDouble>
 </ns0:userParameters>
</ns0:ismrmrdHeader>"#;

fn get(a: &Attrs, k: &str) -> Attr {
    a.iter()
        .find(|(n, _)| n == k)
        .unwrap_or_else(|| panic!("no key {k}"))
        .1
        .clone()
}

fn xyz(v: [i64; 3]) -> Attr {
    Attr::Tuple(v.iter().map(|&i| Attr::Int(i)).collect())
}

#[test]
fn a_prefixed_m4raw_header_reads_every_field() {
    let a = header_fields(M4RAW, 0).unwrap();
    assert_eq!(get(&a, "system_vendor"), Attr::from("XinGaoYi Co.,Ltd."));
    assert_eq!(get(&a, "receiver_channels"), Attr::Int(4));
    assert_eq!(get(&a, "encoded_matrix"), xyz([256, 256, 1]));
    assert_eq!(get(&a, "recon_matrix"), xyz([128, 128, 1]));
    assert_eq!(get(&a, "recon_fov_mm"), Attr::None);
    assert_eq!(get(&a, "slice_thickness_mm"), Attr::Float(5.0));
    assert_eq!(get(&a, "slice_spacing_mm"), Attr::Float(6.0));
    assert_eq!(get(&a, "echo_train_length"), Attr::Float(1.0));
    assert_eq!(get(&a, "echo_spacing"), Attr::from("N/A"));
    assert_eq!(get(&a, "sequence_type"), Attr::from("SpinEcho_TRA"));
    assert_eq!(get(&a, "protocol_name"), Attr::from("T1_SE_5mm_TRS"));
    assert_eq!(get(&a, "bandwidth_hz_px"), Attr::Float(260.5));
    assert_eq!(get(&a, "averages"), Attr::None);
    assert_eq!(get(&a, "TE"), Attr::List(vec![Attr::Float(18.4)]));
}

#[test]
fn a_header_without_an_encoding_reads_its_other_fields() {
    let x = "<ismrmrdHeader><sequenceParameters><TE>3</TE><averages>2</averages></sequenceParameters></ismrmrdHeader>";
    let a = header_fields(x, 0).unwrap();
    assert_eq!(get(&a, "n_encodings"), Attr::Int(0));
    assert_eq!(get(&a, "encoded_matrix"), Attr::None);
    assert_eq!(get(&a, "averages"), Attr::Float(2.0));
    assert_eq!(get(&a, "bandwidth_hz_px"), Attr::None);
    assert_eq!(get(&a, "system_vendor"), Attr::None);
}

#[test]
fn a_later_echo_train_tag_overrides_an_earlier_one() {
    let x = "<ismrmrdHeader><sequenceParameters><echoTrainLength>5</echoTrainLength>\
             <echo_train_length>3</echo_train_length></sequenceParameters></ismrmrdHeader>";
    assert_eq!(
        get(&header_fields(x, 0).unwrap(), "echo_train_length"),
        Attr::Float(5.0)
    );
}

#[test]
fn malformed_or_unparseable_headers_raise() {
    let wrap = |inner: &str| format!("<ismrmrdHeader>{inner}</ismrmrdHeader>");
    let user = |name: &str, value: &str| {
        format!(
            "<userParameters><userParameterLong>{name}{value}</userParameterLong></userParameters>"
        )
    };
    for x in [
        "<ismrmrdHeader><a></b></ismrmrdHeader>".to_string(),
        "<other><x>1</x></other>".to_string(),
        wrap(
            "<acquisitionSystemInformation><receiverChannels>4.5</receiverChannels></acquisitionSystemInformation>",
        ),
        wrap("<sequenceParameters><averages>two</averages></sequenceParameters>"),
        wrap("<sliceThickness>thin</sliceThickness>"),
        wrap(&user("<name>PixelBandwidth</name>", "<value>wide</value>")),
        wrap(&user("<name>PixelBandwidth</name>", "")),
        wrap(&user("", "<value>3</value>")),
    ] {
        assert!(header_fields(&x, 0).is_err(), "{x}");
    }
    assert!(header_fields(M4RAW, 1).is_err());
}
