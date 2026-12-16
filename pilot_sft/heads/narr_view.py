"""CONTEXT_PLAN section 6: the narrating driver's view. H1's view with, on the labelled 10% of training samples, the
reasoner's own line as an ``Instructor:`` line in the prompt and ``Narration: ...`` after the path in the target.

    python pilot_sft/heads/narr_view.py --view <v1-hard-p12> --labels <reason_labels>/labels.json \\
        --train-lines <reasoner run>/train_lines.jsonl --dev-lines <reasoner run>/dev_lines.jsonl --out <new view>

- **Train:** a labelled sample (``labels.json``) gets the line the reasoner wrote for its anchor (the 1 Hz rule: the
  follower 0.5 s later sees its anchor's line), so training matches use; its target gains a second line with its
  narration. Unlabelled samples are H1's items unchanged.
- **Dev:** every item gets the reasoner's line for that item (written at that frame) and its narration target;
  ``dev_nolines.jsonl`` is the same items without the line (the measure "the same driver without lines").
- ``--narrator`` (NARRATION_PLAN N5): every labelled item gets its narration and no line, for a narrator that
  works without the reasoner.
- The ``Instructor:`` line goes right before the prompt's last line (``Predict the path ...``). ``images.zip`` is a
  symbolic link to the source view's. ``view.json`` records the sources and counts.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

NL = chr(10)


def read_lines(path: str) -> Dict[str, str]:
    """id -> the reasoner's line (the first prediction of an id; hand lines repeat ids)."""
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["id"], r["line"].strip())
    return out


def instructor(line: str) -> str:
    line = line.strip()
    return line if line.startswith("Instructor:") else f"Instructor: {line}"


def with_line(item: dict, line: Optional[str], narration: Optional[str]) -> dict:
    out = dict(item)
    if line is not None:
        lines = item["prompt"].split(NL)
        out["prompt"] = NL.join(lines[:-1] + [instructor(line)] + lines[-1:])
    if narration is not None:
        out["target"] = item["target"] + NL + narration
    return out


def build(view: str, labels_path: str, train_lines: str, dev_lines: str, out: str) -> dict:
    labels = json.load(open(labels_path, encoding="utf-8"))
    tl, dl = read_lines(train_lines), read_lines(dev_lines)
    os.makedirs(out, exist_ok=True)
    stats = {"train": 0, "train_labelled": 0, "train_missing_line": 0, "dev": 0, "dev_missing_line": 0}
    with open(os.path.join(view, "train.jsonl"), encoding="utf-8") as fi, \
            open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8") as fo:
        for raw in fi:
            if not raw.strip():
                continue
            it = json.loads(raw)
            stats["train"] += 1
            lab = labels["train"].get(it["id"])
            if lab is not None:
                line = tl.get(lab["anchor"])
                if line is None:
                    stats["train_missing_line"] += 1
                else:
                    it = with_line(it, line, lab["narration"])
                    stats["train_labelled"] += 1
            fo.write(json.dumps(it) + NL)
    with open(os.path.join(view, "dev.jsonl"), encoding="utf-8") as fi, \
            open(os.path.join(out, "dev.jsonl"), "w", encoding="utf-8") as fo, \
            open(os.path.join(out, "dev_nolines.jsonl"), "w", encoding="utf-8") as fn:
        for raw in fi:
            if not raw.strip():
                continue
            it = json.loads(raw)
            stats["dev"] += 1
            lab = labels["dev"].get(it["id"], {})
            line = dl.get(it["id"])
            stats["dev_missing_line"] += line is None
            fo.write(json.dumps(with_line(it, line, lab.get("narration"))) + NL)
            fn.write(json.dumps(with_line(it, None, lab.get("narration"))) + NL)
    link = os.path.join(out, "images.zip")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(view, "images.zip")), link)
    meta = json.load(open(os.path.join(view, "view.json"), encoding="utf-8"))
    meta["narrating_driver"] = {"source_view": os.path.abspath(view), "labels": os.path.abspath(labels_path),
                                "train_lines": os.path.abspath(train_lines), "dev_lines": os.path.abspath(dev_lines),
                                "rule": "docs/archive/CONTEXT_PLAN.md section 6", **stats}
    with open(os.path.join(out, "view.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return stats


def build_narrator(view: str, labels_path: str, out: str) -> dict:
    """NARRATION_PLAN N5: the narrator's view. Every item with a label gets ``Narration: ...`` after its path and no
    ``Instructor:`` line (the narrator works without the reasoner); items without a label are left out."""
    labels = json.load(open(labels_path, encoding="utf-8"))
    os.makedirs(out, exist_ok=True)
    stats = {}
    for split in ("train", "dev"):
        n = kept = 0
        with open(os.path.join(view, f"{split}.jsonl"), encoding="utf-8") as fi, \
                open(os.path.join(out, f"{split}.jsonl"), "w", encoding="utf-8") as fo:
            for raw in fi:
                if not raw.strip():
                    continue
                n += 1
                it = json.loads(raw)
                lab = labels[split].get(it["id"])
                if lab is None:
                    continue
                kept += 1
                fo.write(json.dumps(with_line(it, None, lab["narration"])) + NL)
        stats[split] = {"items": n, "narrated": kept}
    link = os.path.join(out, "images.zip")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(view, "images.zip")), link)
    meta = json.load(open(os.path.join(view, "view.json"), encoding="utf-8"))
    meta["narrator"] = {"source_view": os.path.abspath(view), "labels": os.path.abspath(labels_path),
                        "rule": "docs/archive/NARRATION_PLAN.md N5", **stats}
    with open(os.path.join(out, "view.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--view", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--train-lines", default=None)
    p.add_argument("--dev-lines", default=None)
    p.add_argument("--narrator", action="store_true", help="NARRATION_PLAN N5: narration on every item, no lines")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.narrator:
        print(json.dumps(build_narrator(a.view, a.labels, a.out)))
        return
    if not (a.train_lines and a.dev_lines):
        raise SystemExit("give --train-lines and --dev-lines (or --narrator)")
    print(json.dumps(build(a.view, a.labels, a.train_lines, a.dev_lines, a.out)))


if __name__ == "__main__":
    main()
