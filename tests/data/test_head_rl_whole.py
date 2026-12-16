"""docs/archive/RL_PLAN.md step C (``pilot_sft/heads/rl_whole.py``): the RL scenes and the live features' layout."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import rl_whole  # noqa: E402


def test_rl_items_keep_only_the_listed_scene_tokens(tmp_path):
    rows = [{"id": f"log_a/{t}", "prompt": "p", "image": "i", "target_xy": [[0, 0]] * 8} for t in ("t1", "t2", "t3")]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "tokens.txt").write_text("t3\nt1\n")
    got = rl_whole.rl_items(str(tmp_path), str(tmp_path / "tokens.txt"))
    assert [it["id"] for it in got] == ["log_a/t1", "log_a/t3"]
    assert len(rl_whole.rl_items(str(tmp_path), None)) == 3


def test_live_features_match_the_stored_layout():
    """Hidden states 12/18/24 from the image start on, cut to the batch's longest row, with a right-padding mask."""
    b, T, d, start = 2, 10, 4, 3
    hs = [torch.full((b, T, d), float(i)) for i in range(25)]

    def backbone(**kw):
        assert kw["output_hidden_states"] and not kw["use_cache"]
        return SimpleNamespace(hidden_states=hs)

    am = torch.tensor([[1] * 9 + [0], [1] * 6 + [0] * 4])  # 9 and 6 real tokens; 6 and 3 from the image start on
    feats, mask = rl_whole.live_features(backbone, {"attention_mask": am}, start)
    assert feats.shape == (b, 3, 6, d)
    assert [float(feats[0, j, 0, 0]) for j in range(3)] == [12.0, 18.0, 24.0]
    assert mask.tolist() == [[True] * 6, [True] * 3 + [False] * 3]
