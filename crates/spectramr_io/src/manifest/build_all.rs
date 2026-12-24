//! `build_all`: one manifest per profile found under a databases directory, and the reason for
//! every dataset that has none. A scan that raises is reported, not hidden.

use super::super::core::error::{Error, Result};
use super::profile::table;
use super::scan::build;
use super::source::write;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Outcome {
    pub key: String,
    /// `written`, `refused`, `skipped` or `error`.
    pub status: &'static str,
    pub reason: Option<String>,
    pub records: usize,
    pub seconds: f64,
    pub out: Option<String>,
    pub manifest_digest: Option<String>,
}

fn plain(key: &str, status: &'static str, reason: String) -> Outcome {
    Outcome {
        key: key.to_owned(),
        status,
        reason: Some(reason),
        records: 0,
        seconds: 0.0,
        out: None,
        manifest_digest: None,
    }
}

pub fn build_all(
    databases: &Path,
    out: &Path,
    created_utc: &str,
    relocatable: bool,
) -> Result<Vec<Outcome>> {
    std::fs::create_dir_all(out).map_err(|e| Error::Io(format!("{}: {e}", out.display())))?;
    let t = table()?;
    let mut all: Vec<Outcome> = t
        .refusals
        .iter()
        .map(|r| {
            plain(
                &r.key,
                if r.outcome == "skipped" {
                    "skipped"
                } else {
                    "refused"
                },
                r.reason.clone(),
            )
        })
        .collect();
    for p in &t.profiles {
        let Some(rel) = &p.path else { continue };
        let root = databases.join(rel);
        if !root.exists() {
            all.push(plain(
                &p.key,
                "refused",
                format!("{} is absent", root.display()),
            ));
            continue;
        }
        let start = Instant::now();
        let file = out.join(format!("{}.json", p.key));
        let made = build(&root, p, created_utc, relocatable)
            .and_then(|m| write(&file, &m).map(|d| (m.records.len(), d)));
        let seconds = start.elapsed().as_secs_f64();
        all.push(match made {
            Ok((records, digest)) => Outcome {
                key: p.key.clone(),
                status: "written",
                reason: None,
                records,
                seconds,
                out: Some(file.display().to_string()),
                manifest_digest: Some(digest),
            },
            Err(e) => Outcome {
                seconds,
                ..plain(&p.key, "error", e.to_string())
            },
        });
    }
    Ok(all)
}
