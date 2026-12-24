"""Archive the files of one GitHub release on Zenodo.

Ported from spectramr's `scripts/release/zenodo_deposit.py`. The files come from the GitHub release,
so the archive holds the same bytes that PyPI serves; the version is read from their names.

    python ci/zenodo_deposit.py --tag v0.1.0 --dry-run                 # payload only, no network
    python ci/zenodo_deposit.py --tag v0.1.0 --first-deposit           # a draft of a new record
    python ci/zenodo_deposit.py --tag v0.2.0 --publish                 # a new version (irreversible)

`ZENODO_TOKEN` needs the scopes `deposit:write` and, for `--publish`, `deposit:actions`.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE_API = "https://zenodo.org/api"
SANDBOX_API = "https://sandbox.zenodo.org/api"
REQUIRED = ("title", "upload_type", "creators", "description", "license")

# Both are set once, after the first deposit is published (docs/releasing.md). The concept DOI
# always resolves to the newest version and is the one to cite; the other names the record that
# later versions are added to.
CONCEPT_DOI: str | None = "10.5281/zenodo.25610808"
FIRST_VERSION_DOI: str | None = "10.5281/zenodo.25610809"


def release_files(dist: Path, tag: str) -> list[Path]:
    """The sdist and wheels in `dist`; raises unless both exist and every name carries `tag`."""
    files = sorted(p for p in dist.glob("*") if p.name.endswith((".whl", ".tar.gz")))
    if {p.suffix for p in files} != {".whl", ".gz"}:
        raise RuntimeError(
            f"{dist} must hold an sdist and a wheel, found {[p.name for p in files]}"
        )
    for p in files:
        m = re.fullmatch(r"spectramr_io-([^-]+?)(\.tar\.gz|-.+\.whl)", p.name)
        if m is None or f"v{m[1]}" != tag:
            raise RuntimeError(f"{p.name} is not a file of release {tag}")
    return files


def build_metadata(raw: dict, tag: str) -> dict:
    missing = [k for k in REQUIRED if not raw.get(k)]
    if missing:
        raise RuntimeError(
            f".zenodo.json lacks {missing}; Zenodo would refuse only at publish time"
        )
    if "version" in raw:
        raise RuntimeError(".zenodo.json must not declare a version: it comes from the release tag")
    return {**raw, "version": tag.removeprefix("v")}


def record_id(doi: str) -> str:
    return doi.rsplit(".", 1)[1]


def parent_record(first_deposit: bool, sandbox: bool) -> str | None:
    """The record to add a version to, or None for a new record. A second record is a second
    permanent concept DOI, so on the live archive the caller has to say which one is meant."""
    if sandbox:  # its own id space
        return None
    known = CONCEPT_DOI is not None and FIRST_VERSION_DOI is not None
    if first_deposit and known:
        raise RuntimeError(f"already archived under {CONCEPT_DOI}: drop --first-deposit")
    if not first_deposit and not known:
        raise RuntimeError(
            "CONCEPT_DOI and FIRST_VERSION_DOI are not set in ci/zenodo_deposit.py. Pass "
            "--first-deposit for the first release; for a later one, set them first."
        )
    return None if first_deposit else record_id(FIRST_VERSION_DOI)


def request(url: str, token: str, method: str = "GET", payload=None, data: bytes | None = None):
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        # urllib would default to form-urlencoded, which Zenodo's bucket API answers with a 415.
        headers["Content-Type"] = "application/octet-stream"
    elif payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            text = resp.read().decode()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {url} -> {exc.code}: {exc.read().decode()[:600]}") from exc
    return json.loads(text) if text else {}


def new_version_draft(parent: str, token: str, api: str) -> dict:
    """The open draft of the next version, created if there is none (`newversion` refuses a second)."""
    concept = record_id(CONCEPT_DOI)
    listing = request(f"{api}/deposit/depositions?status=draft&all_versions=true&size=100", token)
    drafts = [
        d for d in listing if not d.get("submitted") and str(d.get("conceptrecid")) == concept
    ]
    if len(drafts) > 1:
        raise RuntimeError(
            f"several open drafts {[d['id'] for d in drafts]}: discard the extra ones"
        )
    if drafts:  # a listing entry omits `files`, so the draft is read again
        return request(f"{api}/deposit/depositions/{drafts[0]['id']}", token)
    made = request(f"{api}/deposit/depositions/{parent}/actions/newversion", token, "POST")
    return request(made["links"]["latest_draft"], token)


def deposit(
    metadata: dict, files: list[Path], token: str, api: str, parent: str | None, publish: bool
) -> dict:
    if parent is None:
        draft = request(f"{api}/deposit/depositions", token, "POST", payload={})
    else:
        draft = new_version_draft(parent, token, api)
        if str(draft.get("conceptrecid")) != record_id(CONCEPT_DOI):
            raise RuntimeError(f"draft {draft['id']} is not a version of {CONCEPT_DOI}")
        for entry in draft.get("files", []):  # copied in from the previous version
            request(entry["links"]["self"], token, "DELETE")
    print(f"draft {draft['id']}: {'new record' if parent is None else f'new version of {parent}'}")
    for path in files:
        request(f"{draft['links']['bucket']}/{path.name}", token, "PUT", data=path.read_bytes())
        print(f"  uploaded {path.name} ({path.stat().st_size} bytes)")
    url = f"{api}/deposit/depositions/{draft['id']}"
    draft = request(url, token, "PUT", payload={"metadata": metadata})
    if not publish:
        print(f"left as a draft; review and publish it at {draft['links']['html']}")
        return draft
    record = request(f"{url}/actions/publish", token, "POST")
    print(f"published: version DOI {record['doi']}, concept DOI {record.get('conceptdoi')}")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive one GitHub release on Zenodo.")
    parser.add_argument("--tag", required=True, help="the release tag, vX.Y.Z")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist", help="the release's files")
    parser.add_argument("--first-deposit", action="store_true", help="create the Zenodo record")
    parser.add_argument("--publish", action="store_true", help="mint the DOI (irreversible)")
    parser.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org")
    parser.add_argument("--dry-run", action="store_true", help="print the payload, no network")
    args = parser.parse_args(argv)

    raw = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    metadata = build_metadata(raw, args.tag)
    files = release_files(args.dist, args.tag)
    parent = parent_record(args.first_deposit, args.sandbox)
    if args.dry_run:
        print(json.dumps({"metadata": metadata}, indent=2))
        print(f"parent record: {parent}; files: {[p.name for p in files]}")
        return 0
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        raise RuntimeError("ZENODO_TOKEN is not set")
    api = SANDBOX_API if args.sandbox else LIVE_API
    deposit(metadata, files, token, api, parent, args.publish)
    return 0


if __name__ == "__main__":
    sys.exit(main())
