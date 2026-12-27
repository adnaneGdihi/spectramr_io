//! The pairing pass: after a scan, each record whose contrast is in the profile's
//! `pairing.input_contrasts` is joined to the record of the same subject whose contrast is the
//! one at the same position in `pairing.target_contrasts`. A record with no such target is
//! stamped with the second of `pairing.status_values`; with one, the first, and it carries the
//! target's path, volume and contrast. When both records name a session the sessions must agree.
//! One target may serve several inputs only where the profile sets `pairing.target_reuse`
//! (sessions or runs of one contrast), in the scan and in `from_pairs` alike; elsewhere two
//! inputs sharing a target raise. Two targets for one input always raise. `declared` validates the profile's
//! block once for both builders. Consumers read `paired` and `unpaired_ulf` today, so the
//! profile spells exactly those.

use super::super::core::error::Result;
use super::super::core::py_json::Value;
use super::record::Record;
use super::strict::{bad, strings};
use std::collections::HashMap;

fn list(dataset: &Value, key: &str) -> Result<Vec<String>> {
    dataset
        .get(&format!("pairing.{key}"))
        .map_or(Ok(vec![]), |v| strings(v, key))
}

/// A pairing a profile declares: its contrasts, position for position, and the two statuses.
pub struct Declared {
    pub inputs: Vec<String>,
    pub targets: Vec<String>,
    /// Paired, then unpaired.
    pub status: [String; 2],
    /// Whether several inputs may name one target.
    pub reuse: bool,
}

/// The pairing the `dataset` block declares, `None` when it declares none; a declaration that
/// cannot be applied raises.
pub fn declared(dataset: &Value) -> Result<Option<Declared>> {
    let (inputs, targets, status) = (
        list(dataset, "input_contrasts")?,
        list(dataset, "target_contrasts")?,
        list(dataset, "status_values")?,
    );
    let kind = dataset.str_at("pairing.kind").unwrap_or_default();
    let reuse = matches!(dataset.get("pairing.target_reuse"), Some(Value::Bool(true)));
    if inputs.is_empty() && targets.is_empty() {
        return match kind {
            "input_target" => bad(
                "pairing",
                "kind input_target names no input_contrasts and target_contrasts",
            ),
            _ if reuse => bad("pairing", "target_reuse is set but no pairing is declared"),
            _ => Ok(None),
        };
    }
    let Ok(status) = <[String; 2]>::try_from(status) else {
        return bad("pairing", NEEDS);
    };
    if kind != "input_target" || inputs.len() != targets.len() {
        return bad("pairing", NEEDS);
    }
    Ok(Some(Declared {
        inputs,
        targets,
        status,
        reuse,
    }))
}

const NEEDS: &str = "input_contrasts and target_contrasts need kind input_target, equal lengths and two status_values (paired, unpaired)";

/// Applies the pairing the `dataset` block declares.
pub fn apply(records: &mut [Record], dataset: &Value) -> Result<()> {
    let Some(Declared {
        inputs,
        targets,
        status,
        reuse,
    }) = declared(dataset)?
    else {
        return Ok(());
    };
    let mut by_target: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        if targets.contains(&r.contrast) {
            by_target
                .entry((r.subject_id.as_str(), r.contrast.as_str()))
                .or_default()
                .push(i);
        }
    }
    let mut stamps: Vec<(usize, Option<usize>)> = Vec::new();
    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        let Some(at) = inputs.iter().position(|c| *c == r.contrast) else {
            continue;
        };
        let found = by_target.get(&(r.subject_id.as_str(), targets[at].as_str()));
        let fits = |j: &&usize| match (&r.session, &records[**j].session) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        let mut hits = found.into_iter().flatten().filter(fits);
        let first = hits.next().copied();
        if let (Some(_), Some(second)) = (first, hits.next()) {
            return bad(
                &format!("record {:?}", r.id),
                format!(
                    "more than one {:?} target for subject {:?}: {:?} and {:?}",
                    targets[at],
                    r.subject_id,
                    records[first.unwrap_or(0)].id,
                    records[*second].id
                ),
            );
        }
        if let (false, Some(j)) = (reuse, first)
            && let Some(prev) = owner.insert(j, i)
        {
            return bad(
                &format!("record {:?}", r.id),
                format!(
                    "shares its target {:?} with record {:?}; the profile does not declare pairing.target_reuse",
                    records[j].id, records[prev].id
                ),
            );
        }
        stamps.push((i, first));
    }
    for (i, t) in stamps {
        let target = t.map(|j| {
            let r = &records[j];
            (r.path.clone(), r.volume.clone(), r.contrast.clone())
        });
        let r = &mut records[i];
        r.pairing_status = Some(status[usize::from(target.is_none())].clone());
        (r.target_path, r.target_volume, r.target_contrast) =
            target.map_or((None, None, None), |(p, v, c)| (Some(p), v, Some(c)));
    }
    Ok(())
}
