"""The static snapshot: a data-free build carries no transcript, no audio and no local path."""

import json
import re

import pytest

from curate import site
from curate.common import ROOT, Run, read_jsonl


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    r = Run(ROOT / "config.yaml")
    if not (r.path("dataset") / "manifest.jsonl").exists():
        pytest.skip("needs a run with an exported dataset")
    out = tmp_path_factory.mktemp("s") / "site"
    site.build(r, out, with_data=False, log=lambda *_: None)
    return r, out


def test_no_transcript_audio_or_local_path(built):
    r, out = built
    bodies = {p.name: p.read_text(encoding="utf-8") for p in (out / "data").glob("*.json")}
    assert bodies and not any(out.rglob("*.ogg")) and not any(out.rglob("*.wav"))
    texts = {x["text"] for x in read_jsonl(r.path("dataset") / "manifest.jsonl") if len(x.get("text") or "") >= 12}
    for name, b in bodies.items():
        assert not re.search("[\u0900-\u0DFF]", b), name
        assert not any(t in b for t in texts), name
        assert "Users" not in b and str(r.work) not in b, name


def test_pages_know_they_are_a_snapshot(built):
    _, out = built
    html = (out / "index.html").read_text(encoding="utf-8")
    info = json.loads(re.search(r"window.CURATE_STATIC = (\{.*?\});", html).group(1))
    assert info["with_data"] is False
    assert (out / "data" / "api_overview.json").exists() and (out / "data" / "api_training.json").exists()
    assert not (out / "data" / "api_segments.json").exists()


def test_refuses_to_replace_a_folder_it_did_not_write(tmp_path):
    (tmp_path / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        site.build(Run(ROOT / "config.yaml"), tmp_path, log=lambda *_: None)
    assert (tmp_path / "keep.txt").exists()
