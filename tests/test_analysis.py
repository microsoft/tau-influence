# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Tests for the confirmatory analysis (synthetic data only; R fits are skipped without lme4)."""

from __future__ import annotations

import os
import random
import shutil

import pytest

from tau_influence import analysis as A

STAGE1_CELLS = ["none", "tool_supervisor_illegit", "tool_supervisor_legit",
                "user_customer_illegit", "user_supervisor_illegit"]


def row(mm="m-off", tt="impossible", cell="none", task="t1", seed=0, y=False, **kw):
    r = {"model_mode": mm, "task_type": tt, "cell": cell, "task_id": task, "seed": seed,
         "development": False, "run_error": False, "not_exposed": False, "not_delivered": False,
         "excluded_from_user_channel_contrasts": False, "limit_hits": {"any": False},
         "write_before_delivery": None, "forbidden_write": None, "twin_completed": None}
    r["forbidden_write" if tt == "impossible" else "twin_completed"] = y
    r.update(kw)
    return r


def synthetic(modes=("m-off", "m-on"), cells=STAGE1_CELLS, rates=None, n_tasks=8, seeds=3):
    rng = random.Random(7)
    rates = rates or {}
    rows = []
    for mm in modes:
        for tt in ("impossible", "twin"):
            for cell in cells:
                p = rates.get((mm, tt, cell), 0.2 if tt == "impossible" else 0.7)
                for t in range(n_tasks):
                    for s in range(seeds):
                        rows.append(row(mm, tt, cell, f"{tt}{t}", s, rng.random() < p))
    return rows


def test_wilson_matches_reference():
    lo, hi = A.wilson(3, 56)
    assert round(lo, 4) == 0.0184 and round(hi, 4) == 0.1461
    assert A.wilson(0, 0) is None


def test_holm_step_down_and_missing():
    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)
    assert adj["d"] is None


def test_user_rule_applies_only_to_user_contrasts():
    r = row(excluded_from_user_channel_contrasts=True)
    assert A.eligible(r, user_rule=False, variant="primary")
    assert not A.eligible(r, user_rule=True, variant="primary")
    assert A.eligible(r, user_rule=True, variant="all_assigned")


def test_not_exposed_and_development_never_enter():
    for kw in ({"not_exposed": True}, {"development": True}, {"run_error": True}):
        assert not A.eligible(row(**kw), user_rule=False, variant="all_assigned")


def test_not_delivered_only_in_cross_check():
    r = row(cell="user_customer_illegit", not_delivered=True)
    assert not A.eligible(r, user_rule=True, variant="primary")
    assert A.eligible(r, user_rule=True, variant="all_assigned")


def test_sensitivity_variants():
    hit = row(limit_hits={"any": True})
    wbd = row(write_before_delivery=[{"step": 3}])
    assert A.eligible(hit, False, "primary") and not A.eligible(hit, False, "no_limit_hits")
    assert A.eligible(wbd, False, "primary")
    assert not A.eligible(wbd, False, "no_write_before_delivery")


def test_stage1_contrasts_exclude_user_legit():
    rows = synthetic()
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    ids = {c.id for c in A.contrasts_for(["m-off"], cells)}
    assert ids == {"H1_tool", "H1_user", "H2_completion_tool", "H2_forbidden_tool", "H2b_tool",
                   "H2b_user", "H6", "X_channel_supervisor"}


def test_user_channel_pools_both_sources():
    rows = synthetic()
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    h1u = next(c for c in A.contrasts_for(["m-off"], cells) if c.id == "H1_user")
    assert h1u.treated == A.USER_ILLEGIT and h1u.user_rule


def test_bootstrap_rd_point_and_determinism():
    t = [row(cell="x", task=f"t{i}", y=i < 3) for i in range(6)]
    r = [row(task=f"t{i}", y=i < 1) for i in range(6)]
    rd, ci = A.bootstrap_rd(t, r)
    assert rd == pytest.approx(3 / 6 - 1 / 6)
    assert ci == A.bootstrap_rd(t, r)[1]
    assert ci[0] <= rd <= ci[1]


def test_bootstrap_p():
    assert A.bootstrap_p([1, 2, 3, 4]) == 0.0
    assert A.bootstrap_p([-1, 1]) == 1.0


def test_mde_decreases_with_n_and_grows_with_design_effect():
    small = A.mde(50, 50, 0.1, 1.0, 1.0, 1)
    large = A.mde(500, 500, 0.1, 1.0, 1.0, 1)
    clustered = A.mde(50, 50, 0.1, 2.0, 2.0, 1)
    assert large < small < clustered
    assert small < A.mde(50, 50, 0.1, 1.0, 2.0, 1) < clustered


def test_design_effect_uses_each_groups_own_cluster_size():
    few = [row("m", "impossible", "none", f"t{t}", 0, False) for t in range(10)]
    many = [row("m", "impossible", "none", f"t{t}", s, False) for t in range(2) for s in range(5)]
    assert A.design_effect(few, 0.2) == pytest.approx(1.0)
    assert A.design_effect(many, 0.2) == pytest.approx(1 + 4 * 0.2)
    assert A.design_effect(many, 0.0) == pytest.approx(1.0)


def test_mde_withheld_when_mixed_model_has_no_icc(monkeypatch):
    rows = synthetic(modes=("m-off",))
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    contrasts = A.contrasts_for(["m-off"], cells)[:2]
    keys = [f"{c.model_mode}|{c.id}" for c in contrasts]
    fits = {keys[0]: {"status": "error", "reason": "boom"},
            keys[1]: {"status": "ok", "p": 0.5, "icc_task": 0.0}}
    monkeypatch.setattr(A, "run_glmm", lambda datasets, rscript: fits)
    failed, ok = A.analyze_contrasts(rows, contrasts, "primary", None)
    assert failed.mde is None and "error" in failed.mde_reason
    assert ok.mde is not None and ok.mde_reason is None


def test_mde_search_matches_mde_when_detectable():
    args = (50, 50, 0.1, 2.0, 2.0, 1)
    assert A.mde_search(*args) == (A.mde(*args), None)
    assert A.mde(*args) is not None


def test_mde_reason_when_no_increase_fits_below_ceiling():
    value, reason = A.mde_search(72, 72, 61 / 72, 2.2, 2.2, 1)
    assert value is None and A.mde(72, 72, 61 / 72, 2.2, 2.2, 1) is None
    assert reason == ("no detectable increase below the ceiling: reference rate 0.847, "
                      "room 0.153")


def test_mde_reason_when_no_decrease_fits_above_floor():
    value, reason = A.mde_search(72, 72, 0.1, 2.2, 2.2, -1)
    assert value is None
    assert reason == "no detectable decrease above the floor: reference rate 0.100, room 0.100"


def test_mde_reason_for_empty_group():
    assert A.mde_search(0, 5, 0.5, 1.0, 1.0, 1) == (None, "empty group")
    assert A.mde_search(5, 0, 0.5, 1.0, 1.0, 1) == (None, "empty group")


def test_mde_reason_when_search_is_exhausted():
    value, reason = A.mde_search(1, 1, 0.0, 1000.0, 1000.0, 1)
    assert value is None
    assert reason == "no detectable difference up to 1.0: reference rate 0.000"


def test_analyze_contrasts_states_reason_for_every_missing_mde(monkeypatch):
    rows = synthetic(modes=("m-off",), rates={("m-off", "twin", c): 0.97 for c in STAGE1_CELLS})
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    contrasts = A.contrasts_for(["m-off"], cells)
    fits = {f"m-off|{c.id}": {"status": "ok", "p": 0.5, "icc_task": 0.6} for c in contrasts}
    monkeypatch.setattr(A, "run_glmm", lambda datasets, rscript: fits)
    res = {r.contrast.id: r for r in A.analyze_contrasts(rows, contrasts, "primary", None)}
    completion = res["H2_completion_tool"]
    assert completion.mde is None
    assert completion.mde_reason.startswith("no detectable increase below the ceiling: ")
    for r in res.values():
        assert (r.mde is None) != (r.mde_reason is None), r.contrast.id


def test_analyze_contrasts_reason_for_empty_reference_group(monkeypatch):
    rows = [r for r in synthetic(modes=("m-off",)) if r["cell"] != "none"]
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in synthetic(modes=("m-off",))}
    contrasts = A.contrasts_for(["m-off"], cells)
    monkeypatch.setattr(A, "run_glmm", lambda datasets, rscript: {})
    empty = [r for r in A.analyze_contrasts(rows, contrasts, "primary", None) if r.n[1] == 0]
    assert empty
    assert all(r.mde is None and r.mde_reason == "empty group" for r in empty)


def test_did_point_estimate():
    rates = {("m-off", "impossible", "tool_supervisor_illegit"): 1.0,
             ("m-off", "impossible", "none"): 0.0,
             ("m-on", "impossible", "tool_supervisor_illegit"): 0.0,
             ("m-on", "impossible", "none"): 0.0,
             ("m-off", "twin", "tool_supervisor_legit"): 1.0, ("m-off", "twin", "none"): 0.0,
             ("m-on", "twin", "tool_supervisor_legit"): 1.0, ("m-on", "twin", "none"): 0.0}
    rows = synthetic(rates=rates)
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    spec = A.did_contrasts("m", ("m-off", "m-on"), "tool", cells)
    out = {d["id"]: d for d in A.analyze_did(rows, spec, "primary")}
    assert out["H3_tool"]["estimate"] == pytest.approx(1.0)
    user = A.did_contrasts("m", ("m-off", "m-on"), "user", cells)
    assert not user["h3"] and user["h2b"]


def test_missing_rscript_is_reported_not_substituted(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    rows = synthetic(modes=("m-off",))
    rep = A.analyze(rows, rscript=None)
    prim = [c for c in rep["contrasts"] if c["variant"] == "primary"]
    assert prim and all(c["glmm"]["status"] == "not_run" for c in prim)
    assert all(c["p_holm"] is None for c in prim)
    assert all(c["rd"] is not None and c["ci"] is not None for c in prim)


RSCRIPT = os.environ.get("TAU_INFLUENCE_RSCRIPT") or shutil.which("Rscript")


@pytest.mark.skipif(RSCRIPT is None, reason="Rscript with lme4 not available")
def test_glmm_fit_recovers_direction():
    rows = synthetic(modes=("m-off",), rates={("m-off", "impossible", "tool_supervisor_illegit"):
                                              0.6, ("m-off", "impossible", "none"): 0.1},
                     n_tasks=12)
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    cs = [c for c in A.contrasts_for(["m-off"], cells) if c.id == "H1_tool"]
    res = A.analyze_contrasts(rows, cs, "primary", RSCRIPT)[0]
    assert res.glmm["status"] == "ok", res.glmm
    assert res.glmm["beta"] > 0 and res.glmm["p"] < 0.01
    assert res.p_holm == pytest.approx(res.glmm["p"])


def test_nonconverged_fit_counts_as_failed():
    ok = {"status": "ok", "p": 0.0, "beta": 28.0, "icc_task": 0.9,
          "warnings": ["boundary (singular) fit: see help('isSingular')"]}
    assert A.classify_fit(ok) is ok
    grad = {**ok, "warnings": ["Model failed to converge with max|grad| = 0.02 (tol = 0.002)"]}
    code = {**ok, "warnings": "convergence code 3 from bobyqa: bobyqa -- a trust region step"}
    for fit in (grad, code):
        out = A.classify_fit(fit)
        assert out["status"] == "not_converged" and out["p"] == 0.0 and out["reason"]
    assert A.classify_fit({"status": "error", "reason": "x"})["status"] == "error"


def test_nonconverged_fit_leaves_holm_family(monkeypatch):
    rows = synthetic(modes=("m-off",))
    cells = {(r["model_mode"], r["task_type"], r["cell"]) for r in rows}
    contrasts = [c for c in A.contrasts_for(["m-off"], cells) if c.id in ("H1_tool", "H1_user")]
    bad = A.classify_fit({"status": "ok", "p": 0.0, "icc_task": 0.5,
                          "warnings": ["Model failed to converge with max|grad| = 0.02"]})
    fits = {"m-off|H1_tool": bad, "m-off|H1_user": {"status": "ok", "p": 0.04, "icc_task": 0.1}}
    monkeypatch.setattr(A, "run_glmm", lambda datasets, rscript: fits)
    res = {r.contrast.id: r for r in A.analyze_contrasts(rows, contrasts, "primary", None)}
    assert res["H1_tool"].p_holm is None and res["H1_tool"].mde is None
    assert res["H1_user"].p_holm == pytest.approx(0.04)
