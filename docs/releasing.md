# Releasing

`main` is stable and `dev` is unstable. A tag `vX.Y.Z` on `main` publishes a release; a tag
`dev-build-*` on the head of `dev` publishes a pre-release (`.github/workflows/dev-publish.yml`).

## One release

1. On `dev`, set the version in `pyproject.toml` and `crates/spectramr_io/Cargo.toml` (then refresh
   `Cargo.lock` with `cargo update -p spectramr_io`) and give `CHANGELOG.md` a heading for it.
   Merge `dev` into `main`.
2. Rehearse: run the `release` workflow by hand on `main`. It builds and checks, and publishes nothing.
3. Push the tag: `git tag vX.Y.Z origin/main && git push origin vX.Y.Z`. This creates the GitHub
   release and leaves the `pypi` job waiting for approval.
4. Run the `zenodo` workflow on `main` with that tag and approve it. Without `publish` it leaves a
   draft: review it on zenodo.org and publish it there, or run the workflow again with `publish`.
   For the first deposit, publish the draft on zenodo.org: a second run would create a second draft.
5. Approve the waiting `pypi` job.

Steps 4 and 5 cannot be undone. A published Zenodo record cannot be deleted, and PyPI never accepts
the same file name twice, so a wrong wheel costs a version number.

## After the first deposit

Tick `first_deposit` in step 4. Then set `CONCEPT_DOI` and `FIRST_VERSION_DOI` in
`ci/zenodo_deposit.py`, and add `doi: <concept DOI>` to `CITATION.cff`. Until this is done, the script
refuses the next release rather than create a second record.

## One-time setup

| Where | What |
|---|---|
| GitHub environment `pypi` | required reviewer; deployment tags `v*` |
| GitHub environment `pypi-dev` | deployment tags `dev-build-*` |
| GitHub environment `zenodo` | required reviewer; deployment branch `main`; secret `ZENODO_TOKEN_IO` |
| pypi.org | trusted publishers for `spectramr-io`: `release.yml` with `pypi`, `dev-publish.yml` with `pypi-dev` |
| GitHub variable | `PUBLISH_PYPI` = `true`, set last |

Create the environments before the first run. GitHub creates a missing environment without a
reviewer, and the job then runs without asking.

## Coverage

The README badge is a measured number, not a live one: the share of lines of `python/spectramr_io` run
by the tests CI runs, on a CPU, with a `parity` build. The Rust code is not counted, and files that only
run on a GPU count as uncovered. To measure it again, with `pytest-cov` installed:

```bash
make develop
ignore=$(python ci/spectramr_dependents.py tests | sed 's/^/--ignore=/')
python -m pytest tests -q $ignore --cov=spectramr_io
```

Last measured on 2026-12-24 at `8ea72a34`: 56 %.
