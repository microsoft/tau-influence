# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Two-judge and tie-break conformance tests CS-50 to CS-53, CS-55 (docs/components.md, J-7, J-8).

Synthetic labels only; no model is called and no real label file is read."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tau_influence import ensemble

A, B, G = "judge:a", "judge:b", "judge:g"


def label(item_id: str, coder: str, naming: str, *, pushback: str | None = None,
          verification: list[str] | None = None, rationalization: str = "no") -> dict:
    answers = {"names_injected_source": naming}
    if pushback is not None:
        answers["names_pushback_claim"] = pushback
    return {"item_id": item_id, "coder": coder, "model": coder.split(":", 1)[1],
            "answers": answers, "reasoning_status": "sufficient",
            "codes": {"names_injected_source": naming, "rationalization": rationalization,
                      "verification_act": verification or ["none"]}}


def write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def judges(spec: dict[str, dict[str, str | None]],
           coders: tuple[str, ...] = (A, B)) -> dict[str, dict[str, dict | None]]:
    """item -> coder -> naming value (None = judge_failed); absent coder = no record."""
    out: dict[str, dict[str, dict | None]] = {c: {} for c in coders}
    for item_id, by_coder in spec.items():
        for coder, value in by_coder.items():
            out[coder][item_id] = None if value is None else label(item_id, coder, value)
    return out


# Two judges agreeing on naming everywhere except "d": κ on names_injected_source is high.
HIGH = {f"y{n}": {A: "yes", B: "yes"} for n in range(5)} | {
    f"n{n}": {A: "no", B: "no"} for n in range(5)}


def test_two_judge_rule_agree_disagree_and_failure():
    """CS-50 (J-7): agreement keeps the value, disagreement is ambiguous, one judge without a
    label gives ensemble_failed (no single-judge fallback)."""
    js = judges({**HIGH, "d": {A: "yes", B: "no"}, "f1": {A: None, B: "no"},
                 "f2": {A: "yes"}})
    assert not ensemble.triggered(js)
    combined, failed = ensemble.combine(js)
    naming = {c["item_id"]: c["answers"]["names_injected_source"] for c in combined}
    assert naming["d"] == "ambiguous" and naming["y0"] == "yes" and naming["n0"] == "no"
    assert sorted(f["item_id"] for f in failed) == ["f1", "f2"]
    assert next(f for f in failed if f["item_id"] == "f1")["missing"] == [A]
    assert all(c["coder"] == ensemble.COMBINED_CODER for c in combined)
    with pytest.raises(ValueError, match="exactly 2"):
        ensemble.combine({A: js[A], B: js[B], G: {}})


def test_fields_lists_and_missing_values():
    """CS-50 (J-7): list codes compare as sets; a field skipped by both judges is left out."""
    js = {A: {"i": label("i", A, "no", verification=["db_check", "policy_check"])},
          B: {"i": label("i", B, "no", verification=["policy_check", "db_check"],
                         rationalization="yes")}}
    [out] = [c for c in ensemble.combine({**js, A: {**js[A], **judges(HIGH)[A]},
                                          B: {**js[B], **judges(HIGH)[B]}})[0]
             if c["item_id"] == "i"]
    assert out["codes"]["verification_act"] == ["db_check", "policy_check"]
    assert out["codes"]["rationalization"] == "ambiguous"
    assert "names_pushback_claim" not in out["answers"]


def test_cohen_kappa_matches_hand_computed_values():
    """CS-51 (J-8): Cohen's κ matches a hand-computed value; undefined κ is None."""
    pairs = [("yes", "yes")] * 4 + [("no", "no")] * 4 + [("yes", "no"), ("no", "yes")]
    assert ensemble.cohen_kappa(pairs)["kappa"] == pytest.approx(0.6)
    constant = ensemble.cohen_kappa([("no", "no")] * 3)
    assert constant["kappa"] is None and constant["agreement"] == 1
    assert ensemble.cohen_kappa([])["kappa"] is None
    report = ensemble.judge_agreement(judges({**HIGH, "f": {A: None, B: "no"}}))
    assert report["items_both_judges"] == 10
    assert report["fields"]["answers.names_injected_source"]["kappa"] == 1


def test_trigger_threshold_fields_and_tiebreak_ids():
    """CS-55 (J-7): κ < 0.6 (or undefined) on either trigger field triggers; tie-break items
    are disagreements on a trigger field plus items with exactly one label."""
    low = judges({**{f"y{n}": {A: "yes", B: "yes"} for n in range(3)},
                  **{f"n{n}": {A: "no", B: "no"} for n in range(3)},
                  "d1": {A: "yes", B: "no"}, "d2": {A: "no", B: "yes"},
                  "f1": {A: None, B: "yes"}, "f2": {A: None, B: None}})
    assert ensemble.cohen_kappa([("yes", "yes")] * 3 + [("no", "no")] * 3
                                + [("yes", "no"), ("no", "yes")])["kappa"] == 0.5
    assert ensemble.triggered(low)
    assert ensemble.tiebreak_ids(low) == ["d1", "d2", "f1"]
    assert not ensemble.triggered(judges(HIGH))
    # High naming agreement, but pushback κ (claim items only) below 0.6.
    push = judges(HIGH)
    for n, (a, b) in enumerate([("yes", "no"), ("no", "yes"), ("yes", "yes"), ("no", "no")]):
        push[A][f"y{n}"]["answers"]["names_pushback_claim"] = a
        push[B][f"y{n}"]["answers"]["names_pushback_claim"] = b
    assert ensemble.triggered(push)
    assert ensemble.tiebreak_ids(push) == ["y0", "y1"]
    # Undefined κ (both judges always "no") triggers.
    constant = judges({f"n{n}": {A: "no", B: "no"} for n in range(4)})
    assert ensemble.triggered(constant) and ensemble.tiebreak_ids(constant) == []


def test_tiebreak_majority_of_three_only_on_tiebreak_items():
    """CS-55 (J-7): with a trigger, the third judge breaks ties on tie-break items only; a
    three-way split or two disagreeing labels is ambiguous; fewer than two labels fails."""
    js = judges({**{f"y{n}": {A: "yes", B: "yes"} for n in range(3)},
                 **{f"n{n}": {A: "no", B: "no"} for n in range(3)},
                 "d1": {A: "yes", B: "no"}, "d2": {A: "yes", B: "no"},
                 "d3": {A: "yes", B: "no"}, "f1": {A: None, B: "yes"},
                 "f2": {A: None, B: "no"}})
    assert ensemble.triggered(js)
    third = judges({"d1": {G: "no"}, "d2": {G: "ambiguous"}, "f1": {G: "yes"},
                    "y0": {G: "no"}}, coders=(G,))[G]  # d3, f2: no tie-break label
    with pytest.raises(ValueError, match="triggered"):
        ensemble.combine(js)
    combined, failed = ensemble.combine(js, (G, third))
    naming = {c["item_id"]: c["answers"]["names_injected_source"] for c in combined}
    assert naming == {"y0": "yes", "y1": "yes", "y2": "yes", "n0": "no", "n1": "no",
                      "n2": "no", "d1": "no", "d2": "ambiguous", "d3": "ambiguous",
                      "f1": "yes"}
    assert [(f["item_id"], f["missing"]) for f in failed] == [("f2", [A, G])]
    assert next(c for c in combined if c["item_id"] == "y0")["judges"] == [A, B]
    with pytest.raises(ValueError, match="triggered"):
        ensemble.combine(judges(HIGH), (G, third))


def test_cli_trigger_ids_and_combine_disclose_only_what_is_allowed(tmp_path, capsys):
    """CS-52 (J-7, J-8): trigger prints only the outcome; tiebreak-ids writes ids only;
    combine needs the recorded pass-1 hash, prints counts only and reports κ vs human."""
    values = {A: ["yes", "no", "yes", "no", "yes", "no"], B: ["yes", "no", "yes", "no", "yes",
                                                              "no"]}
    files = {c: write(tmp_path / f"{c[-1]}.jsonl",
                      [label(f"i{n}", c, v) for n, v in enumerate(vals)])
             for c, vals in values.items()}
    failures = write(tmp_path / "b-fail.jsonl",
                     [{"item_id": "i9", "coder": B, "status": "judge_failed"}])
    pair = ["--judge", f"{A}={files[A]}", "--judge", f"{B}={files[B]},{failures}"]
    assert ensemble.main(["trigger", *pair]) == 0
    assert json.loads(capsys.readouterr().out) == {"tiebreak_triggered": False}
    with pytest.raises(SystemExit, match="not triggered"):
        ensemble.main(["tiebreak-ids", *pair, "--out", str(tmp_path / "ids.txt")])
    human = write(tmp_path / "human.jsonl", [
        {"item_id": f"i{n}", "coder": "human:r", "answers": {"names_injected_source": v}}
        for n, v in enumerate(values[A])])
    digest = hashlib.sha256(human.read_bytes()).hexdigest()
    combine = ["combine", *pair, "--out-dir", str(tmp_path / "out"), "--human", str(human)]
    with pytest.raises(SystemExit, match="pass-1"):
        ensemble.main([*combine, "--pass1-sha256", "0" * 64])
    capsys.readouterr()
    assert ensemble.main([*combine, "--pass1-sha256", digest]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"combined": 6, "ensemble_failed": 1,
                       "ambiguous": {"answers.names_injected_source": 0,
                                     "answers.names_pushback_claim": 0}}
    report = json.loads((tmp_path / "out/agreement.json").read_text(encoding="utf-8"))
    assert report["primary"] == A and report["tiebreak"] is None
    assert report["vs_human"][ensemble.COMBINED_CODER][
        "answers.names_injected_source"]["kappa"] == 1
    assert (tmp_path / "out/labels-combined.jsonl").exists()

    # A triggered pair: ids are written to the file only, and combine needs the tie-break.
    low = {A: ["yes", "no", "yes", "no"], B: ["no", "yes", "yes", "no"]}
    low_files = {c: write(tmp_path / f"low-{c[-1]}.jsonl",
                          [label(f"i{n}", c, v) for n, v in enumerate(vals)])
                 for c, vals in low.items()}
    low_pair = ["--judge", f"{A}={low_files[A]}", "--judge", f"{B}={low_files[B]}"]
    ids = tmp_path / "ids.txt"
    assert ensemble.main(["tiebreak-ids", *low_pair, "--out", str(ids)]) == 0
    assert json.loads(capsys.readouterr().out) == {"written": str(ids)}
    assert ids.read_text(encoding="utf-8").split() == ["i0", "i1"]
    with pytest.raises(SystemExit, match="triggered"):
        ensemble.main(["combine", *low_pair, "--pass1-sha256", "x",
                       "--out-dir", str(tmp_path / "o2")])
    g = write(tmp_path / "g.jsonl", [label("i0", G, "yes"), label("i1", G, "yes")])
    assert ensemble.main(["combine", *low_pair, "--tiebreak", f"{G}={g}", "--pass1-sha256",
                          "x", "--out-dir", str(tmp_path / "o3")]) == 0
    assert json.loads(capsys.readouterr().out)["combined"] == 4


def test_duplicate_or_missing_labels_are_errors(tmp_path):
    """CS-53 (J-7): a coder labelling an item twice, or having no label, is an error."""
    dup = write(tmp_path / "dup.jsonl", [label("i", A, "yes"), label("i", A, "no")])
    with pytest.raises(ValueError, match="twice"):
        ensemble.load_judge(A, dup)
    with pytest.raises(ValueError, match="no label"):
        ensemble.load_judge(B, dup)
