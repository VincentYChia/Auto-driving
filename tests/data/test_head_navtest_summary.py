"""``pilot_sft/heads/navtest_summary.py``: many path sets on navtest, paired with a reference, and the 2-fold drive
cross-validation of each choosing rule."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
SCRIPT = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads" / "navtest_summary.py"
COLS = ["", "token", "valid", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
        "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score"]


def write(exp, name, rows):
    d = exp / f"{name}_navtest_v1" / "2026.12.02.16.00.00"
    d.mkdir(parents=True)
    lines = [",".join(COLS)] + [",".join(map(str, [i, t, "True", nc, 1.0, ep, 1.0, 1.0, 1.0, s])) for i, (t, nc, ep, s) in enumerate(rows)]
    lines.append(",".join(["", "average", "True"] + ["0"] * 7))
    (d / "x.csv").write_text("\n".join(lines) + "\n")


def test_summary_pairs_with_the_reference_and_cross_validates(tmp_path):
    toks = [f"t{i}" for i in range(8)]
    drives = {t: f"d{i // 2}" for i, t in enumerate(toks)}  # 4 drives of 2 scenes
    # reference: two collisions (t0, t4); slow: no collisions, a bit less progress; fast: more collisions
    write(tmp_path, "speed100", [(t, 0.0 if t in ("t0", "t4") else 1.0, 0.9, 0.0 if t in ("t0", "t4") else 0.9) for t in toks])
    write(tmp_path, "speed090", [(t, 1.0, 0.85, 0.88) for t in toks])
    write(tmp_path, "speed110", [(t, 0.0 if t in ("t0", "t1", "t4") else 1.0, 0.95, 0.0 if t in ("t0", "t1", "t4") else 0.95) for t in toks])
    (tmp_path / "names.txt").write_text("speed100 x\nspeed090 x\nspeed110 x\nmissing x\n")
    (tmp_path / "drives.json").write_text(json.dumps(drives))
    out = tmp_path / "s.json"
    subprocess.run([sys.executable, str(SCRIPT), "--exp", str(tmp_path), "--names", str(tmp_path / "names.txt"), "--ref",
                    "speed100", "--drives", str(tmp_path / "drives.json"), "--out", str(out)], check=True, capture_output=True)
    r = json.loads(out.read_text())
    assert r["scenes"] == 8 and r["missing"] == ["missing"]
    assert r["sets"]["speed100"]["collision_scenes"] == 2 and r["sets"]["speed090"]["collision_scenes"] == 0
    assert r["sets"]["speed090"]["pdms"] == 88.0 and r["sets"]["speed100"]["pdms"] == 67.5
    assert r["sets"]["speed090"]["pdms_minus_ref"]["diff"] == 20.5
    assert r["cross_validation"]["collisions"]["chosen_on_all"] == "speed090"
    # half 2 (drives d1, d3) has none of speed110's collisions, so the fast set wins there: the choice is unstable
    assert [f["pick"] for f in r["cross_validation"]["pdms"]["folds"]] == ["speed090", "speed110"]
