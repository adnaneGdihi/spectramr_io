"""ci/zenodo_deposit.py against a recorded API: what is sent, in which order, and what is refused."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONCEPT, FIRST = "10.5281/zenodo.100", "10.5281/zenodo.101"


@pytest.fixture
def mod():
    spec = importlib.util.spec_from_file_location("zenodo_deposit", ROOT / "ci/zenodo_deposit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def archived(mod, monkeypatch):
    monkeypatch.setattr(mod, "CONCEPT_DOI", CONCEPT)
    monkeypatch.setattr(mod, "FIRST_VERSION_DOI", FIRST)
    return mod


@pytest.fixture
def dist(tmp_path):
    for name in (
        "spectramr_io-0.1.0.tar.gz",
        "spectramr_io-0.1.0-cp312-abi3-manylinux_2_28_x86_64.whl",
    ):
        (tmp_path / name).write_bytes(b"x")
    return tmp_path


def fake_api(mod, monkeypatch, drafts=(), concept="100"):
    calls = []
    draft = {
        "id": 7,
        "conceptrecid": concept,
        "links": {"bucket": "B", "html": "H"},
        "files": [{"links": {"self": "OLD"}}],
    }

    def request(url, token, method="GET", payload=None, data=None):
        calls.append((method, url))
        if "status=draft" in url:
            return list(drafts)
        if url.endswith("newversion"):
            return {"links": {"latest_draft": "DRAFT"}}
        return {**draft, "doi": "D"}

    monkeypatch.setattr(mod, "request", request)
    return calls


def test_files_must_belong_to_the_tag(mod, dist):
    assert len(mod.release_files(dist, "v0.1.0")) == 2
    with pytest.raises(RuntimeError, match=r"not a file of release v0\.1\.1"):
        mod.release_files(dist, "v0.1.1")
    next(dist.glob("*.whl")).unlink()
    with pytest.raises(RuntimeError, match="an sdist and a wheel"):
        mod.release_files(dist, "v0.1.0")


def test_metadata_takes_its_version_from_the_tag(mod):
    raw = json.loads((ROOT / ".zenodo.json").read_text())
    assert mod.build_metadata(raw, "v0.1.0")["version"] == "0.1.0"
    with pytest.raises(RuntimeError, match="must not declare a version"):
        mod.build_metadata({**raw, "version": "0.1.0"}, "v0.1.0")
    with pytest.raises(RuntimeError, match="creators"):
        mod.build_metadata({**raw, "creators": []}, "v0.1.0")


def test_a_new_record_is_only_made_on_request(mod, monkeypatch):
    monkeypatch.setattr(mod, "CONCEPT_DOI", None)
    with pytest.raises(RuntimeError, match="--first-deposit"):
        mod.parent_record(first_deposit=False, sandbox=False)
    assert mod.parent_record(first_deposit=True, sandbox=False) is None


def test_an_archived_project_never_gets_a_second_record(archived):
    assert archived.parent_record(first_deposit=False, sandbox=False) == "101"
    with pytest.raises(RuntimeError, match="already archived"):
        archived.parent_record(first_deposit=True, sandbox=False)


def test_a_new_version_drops_old_files_before_uploading(archived, dist, monkeypatch):
    calls = fake_api(archived, monkeypatch)
    archived.deposit({}, archived.release_files(dist, "v0.1.0"), "t", "A", "101", publish=True)
    methods = [m for m, _ in calls]
    assert ("POST", "A/deposit/depositions/101/actions/newversion") in calls
    assert methods.index("DELETE") < methods.index("PUT")
    assert calls[-1] == ("POST", "A/deposit/depositions/7/actions/publish")


def test_a_draft_is_not_published_unless_asked(mod, dist, monkeypatch):
    calls = fake_api(mod, monkeypatch)
    mod.deposit({}, mod.release_files(dist, "v0.1.0"), "t", "A", None, publish=False)
    assert not any(url.endswith("publish") for _, url in calls)


def test_an_open_draft_is_resumed_and_two_are_refused(archived, monkeypatch):
    one = {"id": 7, "conceptrecid": "100", "submitted": False}
    calls = fake_api(archived, monkeypatch, drafts=[one, {**one, "conceptrecid": "9"}])
    assert archived.new_version_draft("101", "t", "A")["id"] == 7
    assert not any(url.endswith("newversion") for _, url in calls)
    fake_api(archived, monkeypatch, drafts=[one, {**one, "id": 8}])
    with pytest.raises(RuntimeError, match="several open drafts"):
        archived.new_version_draft("101", "t", "A")


def test_a_draft_of_another_record_is_refused_before_any_change(archived, dist, monkeypatch):
    calls = fake_api(archived, monkeypatch, concept="999")
    with pytest.raises(RuntimeError, match="not a version of"):
        archived.deposit({}, archived.release_files(dist, "v0.1.0"), "t", "A", "101", publish=True)
    assert not {"DELETE", "PUT"} & {m for m, _ in calls}


def test_the_citation_agrees_with_the_deposit(mod):
    raw = json.loads((ROOT / ".zenodo.json").read_text())
    cff = (ROOT / "CITATION.cff").read_text()
    assert f'title: "{raw["title"]}"' in cff
    assert raw["creators"][0]["orcid"] in cff
    assert re.search(r"(?m)^license: (.+)$", cff)[1].lower() == raw["license"]
    doi = re.search(r'(?m)^doi: "?([^"\n]+)', cff)
    assert (doi and doi[1]) == mod.CONCEPT_DOI
