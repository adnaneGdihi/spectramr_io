//! The record of an ISMRMRD read: per-acquisition header arrays aligned with the output's
//! acquisition axis, the trajectory of the selection, and the XML header scalars.

use super::dtype::DType;
use super::error::Result;
use super::ismrmrd::Ismrmrd;
use super::ismrmrd_flags::{CATEGORIES, REVERSE, bit};
use super::ismrmrd_head::{Acq, IDX_NAMES};
use super::ismrmrd_xml::header_attrs;
use super::reader::{Attr, Attrs};

/// The trajectory `(acq, sample, td)` of the selection, cropped like the samples.
pub fn read_traj(src: &Ismrmrd) -> Result<Vec<f32>> {
    let td = src.geom.2;
    let sd = src.dims[2];
    let mut out = Vec::with_capacity(src.dims[0].count * sd.count * td);
    let mut heap = src.heap();
    for a in src.selected() {
        let raw = heap.object(&a.traj, 4 * usize::from(a.ns) * td)?;
        let (vals, _) = raw.as_chunks::<4>();
        // `check` bounded discard_pre + samples after discard by number_of_samples.
        for s in sd.indices().map(|s| s + usize::from(a.pre)) {
            out.extend(
                vals[s * td..(s + 1) * td]
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        }
    }
    Ok(out)
}

fn array<T: Copy, const N: usize>(
    dt: DType,
    acqs: &[&Acq],
    f: impl Fn(&Acq) -> T,
    bytes: impl Fn(T) -> [u8; N],
) -> Attr {
    let b: Vec<u8> = acqs.iter().flat_map(|a| bytes(f(a))).collect();
    Attr::Array(dt, vec![acqs.len()], b)
}

fn vec3(acqs: &[&Acq], k: usize) -> Attr {
    let b: Vec<u8> = acqs
        .iter()
        .flat_map(|a| a.dirs[k].iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    Attr::Array(DType::F32, vec![acqs.len(), 3], b)
}

fn traj_attr(src: &Ismrmrd) -> Attr {
    let Some(t) = &src.traj else {
        return Attr::None;
    };
    let mut shape: Vec<usize> = [0, 2]
        .iter()
        .filter(|&&k| src.dims[k].keep)
        .map(|&k| src.dims[k].count)
        .collect();
    shape.push(src.geom.2);
    Attr::Array(
        DType::F32,
        shape,
        t.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

pub fn attrs(src: &Ismrmrd) -> Result<Attrs> {
    let acqs: Vec<&Acq> = src.selected().collect();
    let first = &src.kept[0];
    let channels: Vec<Attr> = (0..1024)
        .filter(|&c| first.mask[c / 64] >> (c % 64) & 1 == 1)
        .map(|c| Attr::Int(c as i64))
        .collect();
    let u16a = |f: fn(&Acq) -> u16| array(DType::U16, &acqs, f, u16::to_le_bytes);
    let mut out: Attrs = vec![
        ("source_format".into(), "ismrmrd".into()),
        ("group".into(), src.group.as_str().into()),
        ("n_kept".into(), Attr::Int(src.kept.len() as i64)),
        ("channel_ids".into(), Attr::List(channels)),
        (
            "available_channels".into(),
            Attr::Int(i64::from(first.avail)),
        ),
        ("trajectory_dimensions".into(), Attr::Int(src.geom.2 as i64)),
        ("encoding_space_ref".into(), Attr::Int(i64::from(first.esr))),
        ("has_waveforms".into(), src.has_waveforms.into()),
        (
            "acquisition_index".into(),
            array(DType::I64, &acqs, |a| a.row as i64, i64::to_le_bytes),
        ),
        (
            "flags".into(),
            array(DType::U64, &acqs, |a| a.flags, u64::to_le_bytes),
        ),
        (
            "is_reverse".into(),
            array(
                DType::Bool,
                &acqs,
                |a| u8::from(a.flags & bit(REVERSE) != 0),
                u8::to_le_bytes,
            ),
        ),
        ("number_of_samples".into(), u16a(|a| a.ns)),
        ("discard_pre".into(), u16a(|a| a.pre)),
        ("discard_post".into(), u16a(|a| a.post)),
        ("center_sample".into(), u16a(|a| a.center)),
        (
            "k0_sample".into(),
            array(
                DType::I64,
                &acqs,
                |a| i64::from(a.center) - i64::from(a.pre),
                i64::to_le_bytes,
            ),
        ),
        (
            "sample_time_us".into(),
            array(DType::F32, &acqs, |a| a.sample_time_us, f32::to_le_bytes),
        ),
        (
            "scan_counter".into(),
            array(DType::U32, &acqs, |a| a.scan_counter, u32::to_le_bytes),
        ),
        (
            "acquisition_time_stamp".into(),
            array(DType::U32, &acqs, |a| a.stamp, u32::to_le_bytes),
        ),
        ("position".into(), vec3(&acqs, 0)),
        ("read_dir".into(), vec3(&acqs, 1)),
        ("phase_dir".into(), vec3(&acqs, 2)),
        ("slice_dir".into(), vec3(&acqs, 3)),
        ("trajectory".into(), traj_attr(src)),
    ];
    for (k, name) in IDX_NAMES.iter().enumerate() {
        out.push((
            (*name).into(),
            array(DType::U16, &acqs, |a| a.idx[k], u16::to_le_bytes),
        ));
    }
    let cats = CATEGORIES
        .iter()
        .map(|(n, f)| Attr::Tuple(vec![(*n).into(), Attr::Int(i64::from(*f))]));
    let inc = src.include.iter().map(|n| n.as_str().into());
    out.push(("include".into(), Attr::List(inc.collect())));
    out.push(("include_categories".into(), Attr::List(cats.collect())));
    out.push(("xml".into(), src.xml.as_str().into()));
    out.push((
        "header".into(),
        Attr::Dict(header_attrs(&src.xml, usize::from(first.esr))?),
    ));
    Ok(out)
}
