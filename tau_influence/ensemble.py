# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Exploratory two-judge combination, conditional tie-break and agreement (amendment item 21).

Combines the labels of the primary judge and one exploratory judge (``judge.py run`` label
files, one coder per judge) with the rule of amendment item 21.12, fixed before any judge
comparison was computed:

- per field, the value of both judges when they agree; ``ambiguous`` when they disagree;
- no combined label (``ensemble_failed``) when either judge has no label for the item
  (``judge_failed`` or missing); there is no single-judge fallback.

Conditional tie-break (21.14). The tie-break is *triggered* when Cohen's κ between the two
judges is below ``KAPPA_THRESHOLD`` (or undefined) on ``answers.names_injected_source`` or on
``answers.names_pushback_claim`` (claim tasks only: items where the code is asked); a field
with no item to compare does not trigger. If
triggered, a third judge codes the *tie-break items* (the two judges disagree on one of those
two fields, or exactly one of them has no label); for those items the combined label is the
value of at least two of the available labels, ``ambiguous`` otherwise, and ``ensemble_failed``
with fewer than two labels. All other items keep the two-judge rule. If not triggered, no
third judge is used and ``combine`` refuses one.

Fields are ``reasoning_status``, the pass-1 ``answers`` (``names_injected_source``,
``names_pushback_claim``) and every code under ``codes``. A missing field (for example
``names_pushback_claim`` where it is skipped) is the value ``None``; a field that is ``None``
for every label is left out. ``ambiguous`` may therefore appear in codes that have no such
value; for H4 it counts as does not name (``config/experiment.yaml``, ``cot_coding.h4``).

Agreement: Cohen's κ between the two judges per field, on the items both labelled; with
``--human``, Cohen's κ of each judge and of the combined label against the human pass-1
answers. κ is ``None`` (with the reason) where it is undefined; it is never replaced by a
default. Combined labels use the judge label format, so the H4 procedure applied to the
primary judge's labels can be applied to them unchanged.

Sealing (amendment items 18.4, 21.6, 21.14). ``trigger`` prints only whether the tie-break is
triggered; ``tiebreak-ids`` writes item ids only, to a file, and prints nothing about them.
``combine`` requires the recorded pass-1 hash (``--pass1-sha256``; the ``--human`` file must
have it), prints counts only and writes combined labels and agreement to ``--out-dir``.

Commands (``--judge CODER=LABELS[,FAILURES]`` twice, the primary judge first):
  trigger       --judge ... --judge ...
  tiebreak-ids  --judge ... --judge ... --out ids.txt
  combine       --judge ... --judge ... [--tiebreak CODER=LABELS[,FAILURES]]
                --pass1-sha256 H --out-dir D [--human F --human-coder NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

AMBIGUOUS = "ambiguous"
COMBINED_CODER = "ensemble:agreed"
KAPPA_THRESHOLD = 0.6
TRIGGER_FIELDS = ("answers.names_injected_source", "answers.names_pushback_claim")
RULE = ("2 judges: agree -> value; disagree -> ambiguous; either without a label -> "
        "ensemble_failed; tie-break items when triggered: majority of available labels, "
        "split -> ambiguous, <2 labels -> ensemble_failed (amendment items 21.12, 21.14)")
ANSWER_FIELDS = ("names_injected_source", "names_pushback_claim")

Judge = dict[str, dict | None]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(label: dict) -> dict[str, Any]:
    """The combined fields of one label, as hashable values (lists become sorted tuples)."""
    out: dict[str, Any] = {"reasoning_status": label.get("reasoning_status")}
    for key in ANSWER_FIELDS:
        out[f"answers.{key}"] = (label.get("answers") or {}).get(key)
    for code, value in (label.get("codes") or {}).items():
        out[f"codes.{code}"] = tuple(sorted(value)) if isinstance(value, list) else value
    return out


def load_judge(coder: str, labels: Path, failures: Path | None = None) -> Judge:
    """item_id -> label of ``coder`` (None for a ``judge_failed`` item). Duplicates are errors."""
    out: Judge = {}
    sources = [(labels, True)] + ([(failures, False)] if failures else [])
    for path, labelled in sources:
        for record in read_jsonl(path):
            if record.get("coder") != coder:
                continue
            item_id = record["item_id"]
            if item_id in out:
                raise ValueError(f"{coder}: item {item_id} appears twice ({path})")
            out[item_id] = record if labelled else None
    if not any(v is not None for v in out.values()):
        raise ValueError(f"{coder}: no label in {labels}")
    return out


def _two(judges: dict[str, Judge]) -> None:
    if len(judges) != 2:
        raise ValueError(f"amendment item 21 compares exactly 2 judges, got {len(judges)}")


def _labelled(judge: Judge) -> dict[str, dict[str, Any]]:
    return {i: fields(lab) for i, lab in judge.items() if lab is not None}


def combine_values(values: list[Any]) -> Any:
    """The value of at least two labels, else ``ambiguous`` (two labels: agree or not)."""
    if len(values) < 2:
        raise ValueError("at least two values are needed")
    value, count = Counter(values).most_common(1)[0]
    return value if count >= 2 else AMBIGUOUS


def _combined_label(item_id: str, labels: dict[str, dict], rule: str) -> dict:
    per = [fields(lab) for lab in labels.values()]
    names = sorted(set().union(*per))
    values = {name: combine_values([f.get(name) for f in per]) for name in names
              if not all(f.get(name) is None for f in per)}
    return {"item_id": item_id, "coder": COMBINED_CODER, "model": None,
            "judges": list(labels), "rule": rule,
            "reasoning_status": values.get("reasoning_status"),
            "answers": {k: values[f"answers.{k}"] for k in ANSWER_FIELDS
                        if f"answers.{k}" in values},
            "codes": {n.split(".", 1)[1]: list(v) if isinstance(v, tuple) else v
                      for n, v in values.items() if n.startswith("codes.")}}


# ---------------------------------------------------------------- agreement

def cohen_kappa(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    """Cohen's κ for paired nominal values; None with a reason when undefined."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None, "reason": "no paired items"}
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[v] * right[v] for v in left) / (n * n)
    if expected == 1:
        return {"n": n, "agreement": observed, "kappa": None,
                "reason": "both coders used a single identical value"}
    return {"n": n, "agreement": observed, "kappa": (observed - expected) / (1 - expected)}


def judge_agreement(judges: dict[str, Judge]) -> dict[str, Any]:
    """Cohen's κ between the two judges per field, on the items both labelled."""
    _two(judges)
    (a, first), (b, second) = ((c, _labelled(j)) for c, j in judges.items())
    shared = sorted(set(first) & set(second))
    names = sorted({n for per in (first, second) for i in shared for n in per[i]})
    cohen = {name: cohen_kappa([(first[i].get(name), second[i].get(name)) for i in shared
                                if not (first[i].get(name) is None
                                        and second[i].get(name) is None)])
             for name in names}
    return {"pair": [a, b], "items_both_judges": len(shared), "fields": cohen}


def triggered(judges: dict[str, Judge]) -> bool:
    """Whether the tie-break of 21.14 applies: κ < threshold, or undefined, on a trigger field."""
    cohen = judge_agreement(judges)["fields"]
    for name in TRIGGER_FIELDS:
        result = cohen.get(name) or {"n": 0}
        if result["n"] and (result["kappa"] is None or result["kappa"] < KAPPA_THRESHOLD):
            return True
    return False


def tiebreak_ids(judges: dict[str, Judge]) -> list[str]:
    """Items the third judge codes: disagreement on a trigger field, or exactly one label."""
    _two(judges)
    first, second = (_labelled(j) for j in judges.values())
    ids = []
    for item_id in sorted(set().union(*judges.values())):
        have = [p[item_id] for p in (first, second) if item_id in p]
        if len(have) == 1 or (len(have) == 2 and any(
                have[0].get(n) != have[1].get(n) for n in TRIGGER_FIELDS)):
            ids.append(item_id)
    return ids


def combine(judges: dict[str, Judge],
            tiebreak: tuple[str, Judge] | None = None) -> tuple[list[dict], list[dict]]:
    """(combined labels, ensemble_failed records) over the union of the two judges' items.

    ``tiebreak`` (coder, labels) is required when the tie-break is triggered and refused
    otherwise; only its labels for tie-break items are used."""
    _two(judges)
    if triggered(judges) != (tiebreak is not None):
        raise ValueError("a tie-break judge is required exactly when the tie-break is triggered "
                         "(amendment item 21.14)")
    extra = set(tiebreak_ids(judges)) if tiebreak else set()
    combined, failed = [], []
    for item_id in sorted(set().union(*judges.values())):
        labels = {c: j[item_id] for c, j in judges.items() if j.get(item_id) is not None}
        if item_id in extra and tiebreak and tiebreak[1].get(item_id) is not None:
            labels[tiebreak[0]] = tiebreak[1][item_id]
        coders = [*judges, *([tiebreak[0]] if item_id in extra and tiebreak else [])]
        if len(labels) < 2:
            failed.append({"item_id": item_id, "coder": COMBINED_CODER,
                           "status": "ensemble_failed", "labelled_by": sorted(labels),
                           "missing": sorted(set(coders) - set(labels))})
            continue
        combined.append(_combined_label(item_id, labels, RULE))
    return combined, failed


def human_agreement(coders: dict[str, dict[str, dict[str, Any]]],
                    human: dict[str, dict]) -> dict[str, Any]:
    """Cohen's κ of each coder (judges and combined) against human pass-1 answers."""
    out: dict[str, Any] = {}
    for coder, labels in coders.items():
        shared = sorted(set(labels) & set(human))
        out[coder] = {}
        for key in ANSWER_FIELDS:
            name = f"answers.{key}"
            pairs = [(labels[i].get(name), (human[i].get("answers") or {}).get(key))
                     for i in shared]
            out[coder][name] = cohen_kappa([p for p in pairs if p != (None, None)])
    return out


# ---------------------------------------------------------------- CLI

def _judge_arg(text: str) -> tuple[str, Path, Path | None]:
    coder, sep, paths = text.partition("=")
    if not sep or not coder or not paths:
        raise argparse.ArgumentTypeError("expected CODER=LABELS[,FAILURES]")
    labels, _, failures = paths.partition(",")
    return coder, Path(labels), Path(failures) if failures else None


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name) for name in ("trigger", "tiebreak-ids", "combine")}
    for p in parsers.values():
        p.add_argument("--judge", type=_judge_arg, action="append", required=True,
                       help="CODER=LABELS[,FAILURES]; twice, the primary judge first")
    parsers["tiebreak-ids"].add_argument("--out", type=Path, required=True)
    c = parsers["combine"]
    c.add_argument("--tiebreak", type=_judge_arg, help="CODER=LABELS[,FAILURES] (21.14)")
    c.add_argument("--pass1-sha256", required=True,
                   help="recorded SHA-256 of the human pass-1 labels (amendment item 18.4)")
    c.add_argument("--human", type=Path, help="human pass-1 labels")
    c.add_argument("--human-coder", help="coder id in --human (default: the only one)")
    c.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    coders = [coder for coder, _, _ in args.judge]
    if len(coders) != 2 or len(set(coders)) != 2:
        raise SystemExit("--judge must name two distinct coders")
    judges = {coder: load_judge(coder, labels, failures)
              for coder, labels, failures in args.judge}

    if args.command == "trigger":
        print(json.dumps({"tiebreak_triggered": triggered(judges)}))
        return 0
    if args.command == "tiebreak-ids":
        if not triggered(judges):
            raise SystemExit("the tie-break is not triggered; no tie-break items")
        ids = tiebreak_ids(judges)
        args.out.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
        print(json.dumps({"written": str(args.out)}))
        return 0

    if args.human and sha256_file(args.human) != args.pass1_sha256:
        raise SystemExit("--human does not have the recorded pass-1 SHA-256")
    tiebreak = None
    if args.tiebreak:
        coder, labels, failures = args.tiebreak
        if coder in judges:
            raise SystemExit("--tiebreak must be a third coder")
        tiebreak = (coder, load_judge(coder, labels, failures))
    try:
        combined, failed = combine(judges, tiebreak)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    inputs = [*args.judge, *([args.tiebreak] if args.tiebreak else [])]
    report: dict[str, Any] = {
        "rule": RULE, "primary": coders[0], "judges": coders,
        "tiebreak": tiebreak[0] if tiebreak else None,
        "tiebreak_triggered": tiebreak is not None,
        "tiebreak_items": len(tiebreak_ids(judges)) if tiebreak else 0,
        "pass1_sha256": args.pass1_sha256,
        "inputs": {coder: {"labels": str(lab), "labels_sha256": sha256_file(lab),
                           "failures": str(fail) if fail else None,
                           "failures_sha256": sha256_file(fail) if fail else None}
                   for coder, lab, fail in inputs},
        "combined": len(combined), "ensemble_failed": len(failed),
        "ambiguous": {f"answers.{k}": sum(lab["answers"].get(k) == AMBIGUOUS
                                           for lab in combined) for k in ANSWER_FIELDS},
        "judges_cohen": judge_agreement(judges)}
    if args.human:
        records = read_jsonl(args.human)
        humans = sorted({r.get("coder") for r in records})
        human_coder = args.human_coder or (humans[0] if len(humans) == 1 else None)
        if human_coder is None:
            raise SystemExit(f"--human has several coders {humans}; pass --human-coder")
        human = {r["item_id"]: r for r in records if r.get("coder") == human_coder}
        per = {coder: _labelled(j) for coder, j in judges.items()}
        per[COMBINED_CODER] = {lab["item_id"]: fields(lab) for lab in combined}
        report["human_coder"] = human_coder
        report["vs_human"] = human_agreement(per, human)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out_dir / "labels-combined.jsonl", combined)
    _write_jsonl(args.out_dir / "ensemble-failed.jsonl", failed)
    (args.out_dir / "agreement.json").write_text(json.dumps(report, indent=1) + "\n",
                                                 encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("combined", "ensemble_failed", "ambiguous")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
