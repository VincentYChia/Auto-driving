"""``pilot_sft/heads/narr_view.py``: the narrating driver's view (CONTEXT_PLAN section 6)."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_view as nv  # noqa: E402

PROMPT = "Front camera image (CAM_F0).\nEgo state: speed 1.0 m/s.\nRoute command: straight.\nPredict the path for the next 4 seconds."


def item(i):
    return {"id": i, "image": f"images/{i}.jpg", "prompt": PROMPT, "target": "(1.0, 0.0) (2.0, 0.0)"}


def write_jsonl(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need extra rights on Windows")
def test_build(tmp_path):
    v = tmp_path / "view"
    v.mkdir()
    write_jsonl(v / "train.jsonl", [item("a"), item("b"), item("c"), item("d")])
    write_jsonl(v / "dev.jsonl", [item("x")])
    (v / "images.zip").write_bytes(b"zip")
    (v / "view.json").write_text("{}")
    labels = {"train": {"a": {"anchor": "a", "narration": "Narration: slow down: car ahead braking."},
                        "b": {"anchor": "a", "narration": "Narration: stop."},
                        "d": {"anchor": "z", "narration": "Narration: hold speed."}},
              "dev": {"x": {"anchor": "x", "narration": "Narration: hold speed."}}}
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    write_jsonl(tmp_path / "tl.jsonl", [{"id": "a", "line": "Instructor: car ahead braking."}, {"id": "a", "line": "other"}])
    write_jsonl(tmp_path / "dl.jsonl", [{"id": "x", "line": "nothing notable."}])
    st = nv.build(str(v), str(tmp_path / "labels.json"), str(tmp_path / "tl.jsonl"), str(tmp_path / "dl.jsonl"), str(tmp_path / "out"))
    assert st == {"train": 4, "train_labelled": 2, "train_missing_line": 1, "dev": 1, "dev_missing_line": 0}
    tr = {r["id"]: r for r in map(json.loads, (tmp_path / "out" / "train.jsonl").read_text().splitlines())}
    lines = tr["b"]["prompt"].split("\n")
    assert lines[-2] == "Instructor: car ahead braking." and lines[-1].startswith("Predict the path")  # the anchor's line
    assert tr["b"]["target"] == "(1.0, 0.0) (2.0, 0.0)\nNarration: stop."
    assert tr["c"] == item("c") and tr["d"] == item("d")  # unlabelled, or no line for its anchor: unchanged
    dev = json.loads((tmp_path / "out" / "dev.jsonl").read_text())
    nol = json.loads((tmp_path / "out" / "dev_nolines.jsonl").read_text())
    assert "Instructor: nothing notable." in dev["prompt"] and nol["prompt"] == PROMPT
    assert dev["target"].endswith("Narration: hold speed.") and nol["target"] == dev["target"]
    assert os.path.islink(tmp_path / "out" / "images.zip")


def test_with_line_and_reading(tmp_path):
    assert nv.instructor("car ahead stopped.") == "Instructor: car ahead stopped."
    out = nv.with_line(item("a"), None, None)
    assert out == item("a")


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need extra rights on Windows")
def test_build_narrator(tmp_path):
    v = tmp_path / "view"
    v.mkdir()
    write_jsonl(v / "train.jsonl", [item("a"), item("b")])
    write_jsonl(v / "dev.jsonl", [item("x")])
    (v / "images.zip").write_bytes(b"zip")
    (v / "view.json").write_text("{}")
    labels = {"train": {"a": {"narration": "Narration: stop: car ahead stopped."}},
              "dev": {"x": {"narration": "Narration: hold speed."}}}
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    st = nv.build_narrator(str(v), str(tmp_path / "labels.json"), str(tmp_path / "out"))
    assert st == {"train": {"items": 2, "narrated": 1}, "dev": {"items": 1, "narrated": 1}}
    tr = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert len(tr) == 1 and tr[0]["prompt"] == PROMPT and tr[0]["target"].endswith("\nNarration: stop: car ahead stopped.")
