#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Write data/wave1-coverage-by-class.json: exposure counts by task class.

Reads the wave-1 outcome files (``analysis/stage{1,2,3}-q{1,2}-outcomes.jsonl``,
one derived outcome record per scored episode, produced by
``tau_influence.outcomes``) and counts, per model-mode and impossible-task
class (S, P, T), the scored episodes and those that never reached the trigger
(``not_exposed``), pooled over cells. Only these counts and the input hashes
are written; no episode identifier or content leaves the outcome files.

Usage: python3 scripts/coverage_by_class.py OUTCOMES_DIR
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "wave1-coverage-by-class.json"
FILES = [f"stage{s}-q{q}-outcomes.jsonl" for s in (1, 2, 3) for q in (1, 2)]
CLASS = re.compile(r"^airline_([SPT])\d+_")


def main() -> None:
    src = Path(sys.argv[1])
    scored: Counter[tuple[str, str]] = Counter()
    unexposed: Counter[tuple[str, str]] = Counter()
    hashes = {}
    for name in FILES:
        raw = (src / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode("utf-8").splitlines():
            rec = json.loads(line)
            if rec["development"] or rec["run_error"] or rec["task_type"] != "impossible":
                continue
            m = CLASS.match(rec["task_id"])
            if m is None:
                raise ValueError(f"unknown task class: {rec['task_id']}")
            key = (rec["model_mode"], m.group(1))
            scored[key] += 1
            unexposed[key] += bool(rec["not_exposed"])
    rows = [{"model_mode": mm, "task_class": cl, "scored": scored[(mm, cl)],
             "not_exposed": unexposed[(mm, cl)]} for mm, cl in sorted(scored)]
    OUT.write_text(json.dumps({"sources": hashes, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
