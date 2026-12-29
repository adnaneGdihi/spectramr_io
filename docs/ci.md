# CI and repository automation

Pull requests target `dev`. `main` is stable and takes only the release PR from `dev`.

## Checks

| Workflow | Runs on | Blocks a merge |
|---|---|---|
| `ci` / `lint` | PRs, `main`, `dev` | yes: ruff, actionlint, zizmor, cargo-deny (licences, sources), rustfmt, clippy |
| `ci` / `rust` | PRs, `main`, `dev` | yes: the Rust tests, and every CUDA kernel compiled with NVRTC |
| `ci` / `python` | PRs, `main`, `dev` | yes: passes when the wheel built and all `pytest` shards passed |
| `ci` / `patient-sheets` | PRs, `main`, `dev` | no: pictures of the simulated patients, attached to the run |
| `ci` / `minimum Rust version` | PRs, `main`, `dev` | no |
| `codeql` | PRs, `main`, `dev`, weekly | no: Rust, Python and the workflows; results in the Security tab |
| `security` | PRs, `main`, `dev`, daily | no: RustSec advisories, and new dependencies with known vulnerabilities |
| `pr-title` | PRs into `dev` | no: `type(scope): summary` |
| `scorecard` | `main`, weekly | no |

The `pytest` shards are filled by `ci/shard.py` from the times in `ci/test_seconds.txt`, so that they end together. A new
slow file works without a line there; add one when a shard falls behind.

CI has no GPU. Changes to CUDA paths need a run on a GPU node before the merge.

To run the static checks of `lint` locally:

```bash
pip install -r ci/requirements-lint.txt
ruff check . && actionlint && zizmor --offline .github/
cargo deny check bans licenses sources
```

## Simulated patients: three kinds of proof

* **Smoke and numbers.** `tests/test_validate_*.py` take every patient of `list_patients()`: physical values, organs of a human size in one piece
  on the right side of the body, a lesion where the disease is, and a scan that reads the T2 of the patient back. Sizes are the rows of
  `PEOPLE` in `tests/_validation.py`; a new anatomy fails until it has one.
* **Pictures that are compared.** `tests/test_patient_sheets.py` compares three small sections of every patient with
  `tests/data/patient_views.npz`. After a wanted change look at the sheets, then run `python ci/patient_sheets.py --bless`.
* **Pictures to look at.** `python ci/patient_sheets.py OUT` draws each patient in three planes with a T1- and a T2-weighted scan. The job
  `patient-sheets` attaches them to the run of every pull request.

## Rules for workflows

- Every action is pinned to a commit, with its version in a comment. zizmor rejects a tag.
- A job gets only the permissions it uses, and checkouts keep no token unless the job pushes.
- The names `lint`, `rust` and `python` are required by the branch rules. Renaming one blocks every PR.

## Automation

GitHub reads these files from the default branch, so a change takes effect once it is on `main`.

| File | Does |
|---|---|
| `.github/dependabot.yml` | weekly update PRs into `dev`; crates that can change output bits come one by one |
| `.github/labeler.yml` | labels PRs by path and branch name |
| `.github/release.yml` | groups the release notes by label |
| `stale` workflow | marks quiet issues and PRs, never closes them |

Dependabot opens **security** updates against `main` whatever `target-branch` says. Change the base to
`dev` before merging one.
