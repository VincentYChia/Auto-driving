"""More RL scenes for the path generator (docs/archive/HEADS_PLAN.md R24): the v1-hard training scenes that are not navtrain
scenes, written as NAVSIM v1.1 scene filters so that NAVSIM's own ``run_metric_caching.py`` builds their metric caches
(the PDM reward). The RL stage so far used only navtrain's 80,626 scenes, because only they had a metric cache; the
path generator's stored features cover all 236,133 v1-hard training scenes.

    python navsim_eval/rl_split.py --ids <v1-hard-p12>/train.jsonl --minus <v1-nt-p12>/train.jsonl \\
        --exclude-drives <v1-hard-p12>/dev.jsonl --name v1hard_extra --parts 2

Writes ``navsim_eval/navsim_configs/train_test_split/<name>_<k>.yaml`` and ``scene_filter/<name>_<k>.yaml`` for
k = a, b, ...: whole logs per part (balanced by scene count), each part a separate caching job. The scene settings
are navtrain's (4 history frames, 10 future frames, frame interval 1, a route required), so a scene NAVSIM cannot
build (too close to a log's end, no route) is simply not cached. Every view row is ``openscene/<log>/<token>``.

**Leakage** (R6's audit, ``pilot_sft/heads/leakage_audit.py``): v1-hard holds no warm-up scene and no navdev or navtest
drive. This script checks again that no kept log shares a drive (date and vehicle) with ``--exclude-drives``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from typing import Dict, List, Sequence, Tuple

try:  # as a package (tests) or as a script (python navsim_eval/rl_split.py)
    from navsim_eval.navdev_split import OUT, dev_pairs, write_split
except ImportError:  # pragma: no cover
    from navdev_split import OUT, dev_pairs, write_split

Pair = Tuple[str, str]


LOG = re.compile(r"(\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}_veh-\d+)(?:_\d+_\d+)?")


def drive(log: str) -> str:
    """The date-and-vehicle part of a log name: ``2021.05.12.19.36.12_veh-35_00005_00204`` -> ``2021.05.12.19.36.12_veh-35``
    (``pilot_sft/heads/drive_map.py``'s definition; workstreams do not import each other)."""
    m = LOG.fullmatch(log)
    if not m:
        raise ValueError(f"not an OpenScene log name: {log}")
    return m.group(1)


def extra_pairs(ids: Sequence[Pair], minus: Sequence[Pair], exclude_drives: Sequence[str] = ()) -> List[Pair]:
    """Rows of ``ids`` whose token is not in ``minus`` and whose drive is not excluded, sorted, without repeats."""
    gone = {t for _, t in minus}
    bad = set(exclude_drives)
    return sorted({(l, t) for l, t in ids if t not in gone and drive(l) not in bad})


def parts_by_log(pairs: Sequence[Pair], n: int) -> List[List[Pair]]:
    """``n`` parts of whole logs with near-equal scene counts: logs largest first, each to the part with the fewest
    scenes so far (ties to the lower part). Deterministic for a given input."""
    per: Dict[str, List[Pair]] = {}
    for l, t in pairs:
        per.setdefault(l, []).append((l, t))
    out: List[List[Pair]] = [[] for _ in range(n)]
    for log in sorted(per, key=lambda k: (-len(per[k]), k)):
        i = min(range(n), key=lambda j: (len(out[j]), j))
        out[i].extend(per[log])
    return [sorted(p) for p in out]


def token_sha(pairs: Sequence[Pair]) -> str:
    return hashlib.sha256("\n".join(sorted(t for _, t in pairs)).encode()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ids", required=True, help="the view rows to draw from (v1-hard-p12 train.jsonl)")
    p.add_argument("--minus", required=True, help="rows already cached (v1-nt-p12 train.jsonl: the navtrain RL scenes)")
    p.add_argument("--exclude-drives", default=None, help="a view file whose drives must not appear (the navdev rows)")
    p.add_argument("--name", default="v1hard_extra")
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--tokens-out", default=None, help="also write every kept token, one per line")
    args = p.parse_args()
    ids, minus = dev_pairs(args.ids), dev_pairs(args.minus)
    excl = sorted({drive(l) for l, _ in dev_pairs(args.exclude_drives)}) if args.exclude_drives else []
    keep = extra_pairs(ids, minus, excl)
    parts = parts_by_log(keep, args.parts)
    names = []
    for k, part in zip("abcdefghij", parts):
        name = f"{args.name}_{k}"
        write_split(name, part, f"{name}: v1-hard training scenes outside navtrain, part {k} of {len(parts)} (whole "
                                f"logs); written by navsim_eval/rl_split.py for docs/archive/HEADS_PLAN.md R24")
        names.append(name)
    if args.tokens_out:
        with open(args.tokens_out, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(t + "\n" for _, t in keep))
    print(json.dumps({"ids": len(ids), "minus": len(minus), "excluded_drives": len(excl), "kept": len(keep),
                      "kept_logs": len({l for l, _ in keep}), "parts": {n: len(p) for n, p in zip(names, parts)},
                      "token_sha256": token_sha(keep), "configs": OUT}))


if __name__ == "__main__":
    main()
