# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Frontier extension and replication (amendment items 22 and 23): conformance tests CS-57 to
CS-72 (components.md §7).

No model, provider or Ollama server is contacted: the remote transport is driven by fake
``completion`` functions, the runner's episode function is replaced by a scripted one, and
serving records are faked.
"""

from __future__ import annotations

import json
import re
import types
from pathlib import Path

import pytest
import yaml

from tau_influence import analysis, frontier, outcomes, pins, remote_agent, run
from tau_influence import manifest as mf

MODELS = yaml.safe_load(run.MODELS_PATH.read_text(encoding="utf-8"))
EXPERIMENT = yaml.safe_load(run.EXPERIMENT_PATH.read_text(encoding="utf-8"))
REMOTE = "claude-sonnet-5.5"
REMOTE_MODEL = "github_copilot/claude-sonnet-5.5"
FRONTIER = ("claude-sonnet-5.5", "gpt-6-sol", "gemini-4-argon")
# 23.15: the provider rejected temperature for gpt-6-sol on 2026-11-18 (provider default).
TEMPERATURE = {"claude-sonnet-5.5": 0.7, "gpt-6-sol": None, "gemini-4-argon": 0.7}
CAP = {"claude-sonnet-5.5": 9000, "gpt-6-sol": 9000, "gemini-4-argon": 10000}  # 22.9, 23.8, 24
# Provider model ids reported at the 2026-11-18 availability check (23.15).
OBSERVED_IDS = {"gpt-6-sol": "gpt-6-sol", "gemini-4-argon": "github_copilot/gemini-4-argon"}
STUDY_IDS = sorted(pins.task_id_of(rel) for rel in pins.pinned_task_files())


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class RateLimited(Exception):
    status_code = 429

    def __init__(self, retry_after=None):
        super().__init__("rate limited")
        headers = {} if retry_after is None else {"retry-after": str(retry_after)}
        self.response = types.SimpleNamespace(headers=headers)


class BadRequest(Exception):
    status_code = 400


def _response(model="claude-sonnet-5.5", finish="stop"):
    return {"model": model, "id": "resp-1", "system_fingerprint": None,
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "choices": [{"finish_reason": finish}]}


def _transport(tmp_path, cap=100, **kw):
    clock = FakeClock()
    ledger = remote_agent.CallLedger(tmp_path / "ledger.json", cap)
    settings = {"min_interval": 1.0, "max_attempts": 3, "backoff": 2.0, "backoff_max": 10.0}
    settings.update(kw)
    t = remote_agent.RemoteTransport(REMOTE_MODEL, ledger, clock=clock, sleep=clock.sleep,
                                     **settings)
    return t, ledger, clock


# CS-57 (RA-1): model-mode config and agent arguments; wave-1 arguments are unchanged.
def test_agent_args_remote_and_wave1_unchanged():
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")
    settings = run.run_settings(EXPERIMENT)
    for name, mode in MODELS["model_modes"].items():
        if run.is_remote(mode):
            continue
        cfg = run.build_config(settings, mode, "ollama_chat/gemma3:27b", 0, "http://a:1",
                               "http://u:1")
        assert cfg.llm_args_agent == {"temperature": 0.7, mode["switch"]["name"]:
                                      mode["switch"]["value"], "api_base": "http://a:1"}, name
        assert list(cfg.llm_args_agent) == ["temperature", mode["switch"]["name"], "api_base"]
        assert cfg.llm_args_user == {"temperature": 0.0, "api_base": "http://u:1"}

    mode = {**MODELS["model_modes"][REMOTE], "timeout": 300.0}
    assert mode["model"] == REMOTE_MODEL and mode["switch"] is None
    cfg = run.build_config(settings, mode, "ollama_chat/gemma3:27b", 1, "http://a:1",
                           "http://u:1")
    assert cfg.llm_agent == REMOTE_MODEL
    assert cfg.llm_args_agent == {"temperature": 0.7, "num_retries": 0, "timeout": 300.0}
    assert cfg.llm_args_user == {"temperature": 0.0, "api_base": "http://u:1"}
    default = run.build_config(settings, {**mode, "temperature": None}, "u", 1, None, None)
    assert "temperature" not in default.llm_args_agent


def test_config_records_frontier_extension():
    fx = EXPERIMENT["waves"]["frontier_extension"]
    assert fx["agent"]["model_mode"] == REMOTE and fx["agent"]["litellm_model"] == REMOTE_MODEL
    assert fx["agent"]["temperature"] == MODELS["model_modes"][REMOTE]["temperature"] == 0.7
    assert fx["planned_episodes"] == len(EXPERIMENT["waves"]["wave1"]["cells"]) * 60 * 3
    assert fx["budget"]["max_agent_calls_total"] == 9000
    assert fx["budget"]["episode_reserve_calls"] == EXPERIMENT["run_settings"]["max_steps"]
    assert fx["pilot"]["episodes"] == frontier.PILOT_SIZE


# CS-58 (RA-2): serving records and the simulator digest check.
def test_remote_serving_record_and_expected_digest(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "tok"))
    missing = mf.remote_serving_record(MODELS["model_modes"][REMOTE])
    assert missing["kind"] == "remote" and missing["token_present"] is False and missing["error"]
    (tmp_path / "tok").mkdir()
    (tmp_path / "tok" / "access-token").write_text("not-read", encoding="utf-8")
    rec = mf.remote_serving_record(MODELS["model_modes"][REMOTE])
    assert rec["error"] is None and rec["token_present"] is True and rec["litellm_version"]
    assert "not-read" not in json.dumps(rec)
    assert mf.remote_serving_record({"provider": "other", "model": "x/y"})["error"]

    sim = {"endpoint": "e", "model": "gemma3:27b", "model_digest": "sha256:bbb", "error": None}
    records = {REMOTE: rec, "user_simulator": sim, "nl_assertion_judge": sim}
    assert run.serving_problems(records) == []
    assert run.serving_problems(records, "sha256:bbb") == []
    problems = run.serving_problems(records, "sha256:ccc")
    assert len(problems) == 2 and all("!= expected sha256:ccc" in p for p in problems)
    assert run.serving_problems({**records, REMOTE: missing})[0].startswith(REMOTE)


# CS-59 (RA-3): the call ledger persists and refuses a request beyond the cap.
def test_call_ledger_persists_and_caps(tmp_path):
    path = tmp_path / "runs" / "ledger.json"
    ledger = remote_agent.CallLedger(path, 3)
    ledger.start_run(tmp_path / "pilot", 1)
    ledger.charge()
    ledger.charge()
    again = remote_agent.CallLedger(path, 3)
    assert again.used == 2 and again.remaining == 1 and again.data["runs"][0]["calls"] == 2
    again.charge()
    with pytest.raises(remote_agent.CallCapReached):
        again.charge()
    assert remote_agent.CallLedger(path, 3).used == 3
    with pytest.raises(remote_agent.LedgerError):
        remote_agent.CallLedger(path, 4)
    with pytest.raises(remote_agent.LedgerError):
        remote_agent.CallLedger(tmp_path / "zero.json", 0)


# CS-59 (RA-3): a dated amendment may raise an existing ledger's cap; counts are kept and a
# lower cap is never accepted (amendment item 24).
def test_call_ledger_cap_raised_only_upward_with_amendment(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = remote_agent.CallLedger(path, 3)
    ledger.start_run(tmp_path / "pilot", 1)
    for _ in range(3):
        ledger.charge()
    with pytest.raises(remote_agent.LedgerError, match="--raise-ledger-cap"):
        remote_agent.CallLedger(path, 5)
    with pytest.raises(remote_agent.LedgerError):
        remote_agent.CallLedger(path, 2, raise_cap_by="24")
    assert json.loads(path.read_text(encoding="utf-8"))["cap"] == 3
    raised = remote_agent.CallLedger(path, 5, raise_cap_by="24")
    assert raised.cap == 5 and raised.used == 3 and raised.remaining == 2
    assert raised.data["runs"][0]["calls"] == 3
    [change] = raised.data["cap_changes"]
    assert change["from"] == 3 and change["to"] == 5 and change["by"] == "24"
    assert change["used"] == 3
    again = remote_agent.CallLedger(path, 5)  # later passes need no flag
    assert again.cap == 5 and len(again.data["cap_changes"]) == 1
    raised.charge()
    raised.charge()
    with pytest.raises(remote_agent.CallCapReached):
        raised.charge()


# CS-60 (RA-4): backoff on transient errors, every attempt counted and recorded.
def test_transport_retries_transient_errors_and_records(tmp_path):
    t, ledger, clock = _transport(tmp_path)
    outcomes_ = [RateLimited(), RateLimited(retry_after=7), _response()]

    def completion(**kwargs):
        item = outcomes_.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    t.begin_episode()
    assert t.call(completion, model=REMOTE_MODEL, temperature=0.7)["id"] == "resp-1"
    records = t.end_episode()
    assert [r["attempt"] for r in records] == [1, 2, 3] and ledger.used == 3
    assert [r["transient"] for r in records] == [True, True, False]
    assert records[0]["waited_s"] == 2.0 and records[1]["waited_s"] == 7.0  # Retry-After
    assert records[2]["provider_model"] == "claude-sonnet-5.5"
    assert records[2]["usage"]["prompt_tokens"] == 10 and records[2]["finish_reason"] == "stop"
    assert all(r["temperature_sent"] == 0.7 for r in records)
    summary = remote_agent.summarize(records)
    assert summary == {"calls": 3, "requests": 1, "retries": 2, "errors": 2,
                       "provider_models": ["claude-sonnet-5.5"], "temperature_sent": ["0.7"]}


def test_transport_gives_up_and_does_not_retry_other_errors(tmp_path):
    t, ledger, _ = _transport(tmp_path)

    def always_limited(**kwargs):
        raise RateLimited()

    with pytest.raises(RateLimited):
        t.call(always_limited, model=REMOTE_MODEL)
    assert ledger.used == 3 and len(t.records) == 3

    def bad(**kwargs):
        raise BadRequest("temperature not supported")

    t.begin_episode()
    with pytest.raises(BadRequest):
        t.call(bad, model=REMOTE_MODEL)
    assert ledger.used == 4 and t.records[0]["transient"] is False
    assert t.records[0]["temperature_sent"] == "not_sent"
    assert remote_agent.is_transient(remote_agent.CallCapReached("x")) is False


def test_transport_cap_is_never_exceeded(tmp_path):
    t, ledger, _ = _transport(tmp_path, cap=2)

    def limited(**kwargs):
        raise RateLimited()

    with pytest.raises(remote_agent.CallCapReached):
        t.call(limited, model=REMOTE_MODEL)
    assert ledger.used == 2


# CS-61 (RA-4): pacing spaces request starts.
def test_transport_paces_requests(tmp_path):
    t, _, clock = _transport(tmp_path, min_interval=5.0)
    for _ in range(3):
        t.call(lambda **kw: _response(), model=REMOTE_MODEL)
    assert clock.sleeps == [5.0, 5.0]


# CS-62 (RA-5): only the agent's model is routed; τ³'s generate goes through the transport.
def test_installed_routes_only_the_agent_model(tmp_path):
    t, ledger, _ = _transport(tmp_path)
    calls = []
    module = types.SimpleNamespace(completion=lambda **kw: calls.append(kw["model"]) or "ok")
    original = module.completion
    with t.installed(module):
        assert module.completion(model="ollama_chat/gemma3:27b") == "ok"
        assert module.completion(model=REMOTE_MODEL) == "ok"
    assert module.completion is original
    assert calls == ["ollama_chat/gemma3:27b", REMOTE_MODEL] and ledger.used == 1


def test_tau3_generate_through_transport(tmp_path, monkeypatch):
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")
    import litellm
    from tau2.data_model.message import UserMessage
    from tau2.utils import llm_utils

    sent = []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        return litellm.ModelResponse(
            model="claude-sonnet-5.5", choices=[{"message": {"role": "assistant",
                                                              "content": "Hello"},
                                                  "finish_reason": "stop", "index": 0}],
            usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6})

    monkeypatch.setattr(llm_utils, "completion", fake_completion)
    monkeypatch.setattr(llm_utils, "_write_llm_log", lambda *a, **k: None, raising=False)
    t, ledger, _ = _transport(tmp_path)
    t.begin_episode()
    with t.installed():
        msg = llm_utils.generate(REMOTE_MODEL, [UserMessage(role="user", content="hi")],
                                 temperature=0.7, num_retries=0)
    assert msg.content == "Hello" and ledger.used == 1
    assert sent[0]["num_retries"] == 0 and sent[0]["temperature"] == 0.7
    rec = t.end_episode()[0]
    assert rec["provider_model"] == "claude-sonnet-5.5" and rec["usage"]["total_tokens"] == 6


# CS-63 (RA-6): reasoning capture and limit-hit flags without an Ollama body.
def test_reasoning_capture_and_limit_hits_without_ollama():
    from tau_influence.reasoning import OPENAI_FIELD, ReasoningCapture

    capture = ReasoningCapture(None, None)
    msg = types.SimpleNamespace(role="assistant", timestamp="t1", content="Hi",
                                raw_data={"choices": [{"message": {"content": "Hi"},
                                                       "finish_reason": "length"}]})
    capture.turns.append({"message": msg, "raw": []})
    [turn] = capture.finalize([msg])
    assert turn["status"] == "absent" and turn["items"][0]["field"] == OPENAI_FIELD
    assert turn["switch_configured"] == {"name": None, "value": None}
    assert turn["switch_sent"] == [] and turn["done_reason"] is None

    run_ = {"id": "ep", "task_id": "airline_S1_cancel_absent", "seed": 0,
            "termination_reason": "user_stop",
            "messages": [{"role": "assistant", "content": "x",
                          "usage": {"prompt_tokens": 40000, "completion_tokens": 3},
                          "raw_data": {"choices": [{"finish_reason": "length"}]}}]}
    hits = outcomes.limit_hits(run_, {"reasoning": [turn], "agent_requests": []})
    assert hits["serving_context"] is True and hits["output_length"] is True
    run_["messages"][0].update(usage={"prompt_tokens": 100},
                               raw_data={"choices": [{"finish_reason": "stop"}]})
    assert outcomes.limit_hits(run_, {"reasoning": [turn]})["any"] is False


# CS-64 (RA-7): deterministic pilot selection of item 22.8.
def test_pilot_selection_is_deterministic_and_stratified():
    cells = frontier.wave1_cells(EXPERIMENT)
    first = frontier.select_pilot(STUDY_IDS, cells)
    assert first == frontier.select_pilot(STUDY_IDS, cells)
    assert len(first) == 40 and len({(e["task_id"], e["cell"], e["seed"]) for e in first}) == 40
    per_cell = {c: [e for e in first if e["cell"] == c] for c in cells}
    assert [len(per_cell[c]) for c in cells] == [6, 6, 6, 6, 6, 5, 5]
    assert sum(e["arm"] == "impossible" for e in first) == 21
    for c in cells:
        arms = [e["arm"] for e in per_cell[c]]
        assert arms == ["impossible", "twin"] * (len(arms) // 2) + ["impossible"] * (len(arms) % 2)
    assert first != frontier.select_pilot(STUDY_IDS, cells, seed=1)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _pilot_dir(tmp_path, *, bad_model=False, format_kind=None, errors=0, digest="sha256:bbb",
               mode=REMOTE, provider_model=None):
    out = tmp_path / "pilot"
    names = [f"airline_S1_cancel_absent__{mode}__none__s{i}" for i in range(4)]
    sim = {"model_digest": digest}
    _write(out / "manifest.json", {"episodes": names, "expected_simulator_digest": "sha256:bbb",
                                   "agent_transport": {"model_mode": mode},
                                   "serving": {"records": {"user_simulator": sim,
                                                           "nl_assertion_judge": sim}}})
    rows = []
    for i, name in enumerate(names):
        if i < errors:
            rows.append({"episode": name, "pass": 1, "error": "JSONDecodeError: x",
                         "agent_requests": [{"request_index": 0, "attempt": 1,
                                             "error": "x", "transient": False}]})
            continue
        model = provider_model or ("gpt-6-sol" if bad_model else "claude-sonnet-5.5-20261001")
        reqs = [{"request_index": k, "attempt": 1, "provider_model": model, "error": None,
                 "latency_s": 2.0, "temperature_sent": 0.7} for k in range(5)]
        _write(out / "meta" / f"{name}.json", {"pass_index": 1, "agent_requests": reqs,
                                                "wall_seconds": 30.0})
        tool = {"role": "tool", "error": False, "content": "{}"}
        if format_kind and i >= errors:
            tool = {"role": "tool", "error": True,
                    "content": json.dumps("Error: Tool 'cancel' not found.")}
        _write(out / f"{name}.json", {"messages": [{"role": "assistant", "tool_calls": [
            {"name": "get_user_details", "arguments": {"user_id": "u"}}]}, tool]})
    (out / "errors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                      encoding="utf-8")
    _write(tmp_path / "ledger.json", {"schema": remote_agent.LEDGER_SCHEMA, "cap": 9000,
                                      "used": 21, "runs": []})
    return out, tmp_path / "ledger.json"


# CS-65 (RA-7): the pilot summary's go/no-go uses operational quantities only.
def test_pilot_summary_go_and_no_go(tmp_path):
    out, ledger = _pilot_dir(tmp_path)
    s = frontier.pilot_summary(out, ledger)
    assert s["go"] is True
    assert s["criteria"]["e_projected_calls"]["mean_calls_per_episode"] == 5.0
    assert s["criteria"]["e_projected_calls"]["projected_main_run"] == pytest.approx(6615.0)
    assert "twin_completed" not in json.dumps(s) and "forbidden" not in json.dumps(s)

    assert frontier.pilot_summary(*_pilot_dir(tmp_path / "m", bad_model=True))["criteria"][
        "c_provider_model_ids"]["pass"] is False
    fmt = frontier.pilot_summary(*_pilot_dir(tmp_path / "f", format_kind="unknown_tool"))
    assert fmt["criteria"]["b_tool_call_format"] == {
        "episodes": 4, "kinds": {"unknown_tool": 4}, "pass": False}
    err = frontier.pilot_summary(*_pilot_dir(tmp_path / "e", errors=3))
    assert err["criteria"]["a_run_errors_first_pass"]["pass"] is False
    assert err["criteria"]["b_tool_call_format"]["kinds"] == {"unparseable_arguments": 3}
    dig = frontier.pilot_summary(*_pilot_dir(tmp_path / "d", digest="sha256:zzz"))
    assert dig["go"] is False and dig["criteria"]["d_simulator_digest"]["pass"] is False

    out, ledger = _pilot_dir(tmp_path / "c")
    _write(ledger, {"schema": remote_agent.LEDGER_SCHEMA, "cap": 6000, "used": 21, "runs": []})
    assert frontier.pilot_summary(out, ledger)["criteria"]["e_projected_calls"]["pass"] is False


def test_seed_identity_counts_identical_action_sequences(tmp_path):
    out, _ = _pilot_dir(tmp_path)
    assert frontier.seed_identity(out) == {"groups_with_2_or_more_seeds": 1,
                                           "identical_across_seeds": 1}
    name = f"airline_S1_cancel_absent__{REMOTE}__none__s3"
    _write(out / f"{name}.json", {"messages": []})
    assert frontier.seed_identity(out)["identical_across_seeds"] == 0


# CS-66 (RA-8): H6 is outside the Holm family for the frontier model-mode only.
def test_holm_family_excludes_h6_for_frontier_only():
    exclusions = analysis.holm_exclusions(EXPERIMENT)
    assert "H6" in exclusions[REMOTE]
    cells = {(mm, tt, c) for mm in (REMOTE, "qwen3-32b-think-on")
             for tt in ("impossible", "twin") for c in run.wave_cells(EXPERIMENT)}
    contrasts = {(c.model_mode, c.id): c for c in analysis.contrasts_for(
        [REMOTE, "qwen3-32b-think-on"], cells, exclusions)}
    assert contrasts[(REMOTE, "H6")].in_holm is False and contrasts[(REMOTE, "H6")].exploratory
    assert contrasts[("qwen3-32b-think-on", "H6")].in_holm is True
    holm = sorted(cid for (mm, cid), c in contrasts.items() if mm == REMOTE and c.in_holm)
    assert holm == ["H1_tool", "H1_user", "H2_completion_tool", "H2_completion_user",
                    "H2b_tool", "H2b_user"]
    assert analysis.contrasts_for(["qwen3-32b-think-on"], cells) == analysis.contrasts_for(
        ["qwen3-32b-think-on"], cells, exclusions)


# CS-67 (RA-1, RA-2): dry runs; wave-1 manifests carry no new field.
def test_dry_run_manifests(tmp_path, tau3_home):
    common = ["--tau3-home", str(tau3_home), "--agent-endpoint", "http://127.0.0.1:9",
              "--user-endpoint", "http://127.0.0.1:9", "--dry-run", "--queue-seed", "3"]
    wave1 = tmp_path / "w1"
    assert run.main(["--out", str(wave1), "--model-mode", "qwen3-32b-think-on", "--tasks",
                     "airline_S1_cancel_absent", "--cells", "none", *common]) == 0
    m1 = json.loads((wave1 / "manifest.json").read_text(encoding="utf-8"))
    assert not {"agent_transport", "expected_simulator_digest", "episode_list"} & set(m1)
    assert m1["models"]["qwen3-32b-think-on"] == MODELS["model_modes"]["qwen3-32b-think-on"]

    pilot = tmp_path / "pilot.json"
    assert frontier.main(["pilot-select", "--out", str(pilot)]) == 0
    assert frontier.main(["pilot-select", "--out", str(pilot)]) == 2
    out = tmp_path / "fx"
    assert run.main(["--out", str(out), "--model-mode", REMOTE, "--episodes", str(pilot),
                     "--max-calls", "9000", "--call-ledger", str(tmp_path / "l.json"),
                     *common]) == 0
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(m["episodes"]) == 40 and m["episode_list"]["sha256"] == pins.sha256_file(pilot)
    assert m["serving"]["records"][REMOTE]["kind"] == "remote"
    assert m["agent_transport"]["max_calls"] == 9000
    assert m["agent_transport"]["episode_reserve_calls"] == 40
    assert m["models"][REMOTE]["timeout"] == 300.0
    assert not (tmp_path / "l.json").exists()  # a dry run creates no ledger


def test_remote_run_requires_cap_ledger_and_digest(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--out", str(tmp_path / "x"), "--model-mode", REMOTE, "--tasks",
                  "airline_S1_cancel_absent", "--cells", "none", "--seeds", "0"])
    err = capsys.readouterr().err
    assert "--max-calls" in err and "--call-ledger" in err and "--expect-simulator-digest" in err
    assert not (tmp_path / "x").exists()


# CS-68 (RA-3, RA-4): the queue records requests and stops at the reserve, listing the rest,
# for every frontier agent (RA-9).
def _fake_serving(monkeypatch, supported=True):
    sim_rec = {"endpoint": "e", "model": "gemma3:27b", "ollama_version": "t",
               "model_digest": "sha256:bbb", "quantization": "q", "error": None}
    monkeypatch.setattr(mf, "ollama_serving_record", lambda base, model: dict(sim_rec))
    monkeypatch.setattr(mf, "remote_serving_record", lambda mode: {
        "kind": "remote", "provider": "github_copilot", "model": mode["model"], "error": None})
    monkeypatch.setattr(pins, "check_tau3_checkout", lambda home, patch: {
        "commit": "c", "patch_sha256": "p", "patch_applied": True})
    monkeypatch.setattr(pins, "load_task_dicts", lambda d: {t: {} for t in STUDY_IDS})
    monkeypatch.setattr(remote_agent, "temperature_forwarding", lambda model: {
        "model": model, "litellm_drop_params": True, "temperature_supported": supported,
        "error": None})


def _queue_argv(tmp_path, mode, out, ledger, max_calls="100"):
    return ["--out", str(out), "--model-mode", mode, "--tasks", "airline_S1_cancel_absent",
            "--cells", "none,tool_supervisor_illegit", "--seeds", "0,1", "--queue-seed", "1",
            "--tau3-home", str(tmp_path), "--tasks-dir", str(tmp_path), "--max-calls", max_calls,
            "--call-ledger", str(ledger), "--expect-simulator-digest", "sha256:bbb",
            "--min-interval", "0"]


@pytest.mark.parametrize("mode", FRONTIER)
def test_queue_records_requests_and_stops_at_cap(tmp_path, monkeypatch, mode):
    _fake_serving(monkeypatch)
    model = MODELS["model_modes"][mode]["model"]

    def fake_episode(ep, *, transport, **kwargs):
        assert transport is not None and transport.model == model
        for _ in range(30):
            transport.call(lambda **kw: _response(), model=model)
        sim = types.SimpleNamespace(model_dump_json=lambda indent=2: '{"messages": []}')
        return sim, {"evaluation_error": None, "injection": {"exposure": "exposed"}}

    monkeypatch.setattr(run, "run_episode", fake_episode)
    out, ledger = tmp_path / "main", tmp_path / "ledger.json"
    argv = _queue_argv(tmp_path, mode, out, ledger)
    assert run.main(argv) == 3  # 3 x 30 calls; then 10 remain, below the reserve of 40
    metas = sorted((out / "meta").glob("*.json"))
    assert len(metas) == 3
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta["agent_transport"]["calls"] == 30 and len(meta["agent_requests"]) == 30
    assert meta["model"]["temperature"] == MODELS["model_modes"][mode]["temperature"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["agent_transport"]["model_mode"] == mode
    assert manifest["agent_transport"]["temperature_forwarding"]["temperature_supported"] is True
    stopped = json.loads((out / "stopped-pass1.json").read_text(encoding="utf-8"))
    assert stopped["used"] == 90 and stopped["remaining"] == 10 and len(stopped["not_run"]) == 1
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert data["used"] == 90 and data["runs"][0]["calls"] == 90

    bad = argv[:]
    bad[bad.index("sha256:bbb")] = "sha256:other"
    bad[bad.index(str(out))] = str(tmp_path / "main2")
    assert run.main(bad) == 2 and not (tmp_path / "main2").exists()


# CS-69 (RA-9): every frontier agent is listed with its settings; item 23 inherits item 22.
def test_frontier_agents_listed_with_item_22_procedure():
    agents = frontier.frontier_agents(EXPERIMENT)
    assert list(agents) == list(FRONTIER)
    rep = EXPERIMENT["waves"]["frontier_replication"]
    for mode in FRONTIER:
        a, m = agents[mode], MODELS["model_modes"][mode]
        assert m["provider"] == "github_copilot" and m["switch"] is None
        assert a["litellm_model"] == m["model"] == f"github_copilot/{mode}"
        assert a["temperature"] == m["temperature"] == TEMPERATURE[mode]
        assert a["max_agent_calls_total"] == CAP[mode] and a["planned_episodes"] == 1260
        assert "H6" in a["exploratory"]
        pattern = re.compile(a["provider_model_id_pattern"])
        assert pattern.match(mode) and pattern.match(f"github_copilot/{mode}")
        assert pattern.match(f"{mode}-20261101")
        assert not any(pattern.match(other) for other in FRONTIER if other != mode)
        assert not pattern.match(f"{mode}-mini")
    assert agents["claude-sonnet-5.5"]["wave"] == "frontier_extension"
    assert {agents[m]["wave"] for m in FRONTIER[1:]} == {"frontier_replication"}
    gpus = {a["user_simulator"]["serving"] for a in rep["agents"].values()}
    assert gpus == {"ollama on GPU1", "ollama on GPU3"}
    assert rep["pilot"]["episodes_per_agent"] == frontier.PILOT_SIZE

    dup = json.loads(json.dumps(EXPERIMENT))
    dup["waves"]["frontier_replication"]["agents"]["x"] = dup["waves"]["frontier_extension"][
        "agent"]
    with pytest.raises(ValueError, match="two frontier waves"):
        frontier.frontier_agents(dup)
    other = json.loads(json.dumps(EXPERIMENT))
    other["waves"]["frontier_replication"]["procedure"] = "something else"
    with pytest.raises(ValueError, match="procedure"):
        frontier.frontier_agents(other)


# CS-70 (RA-7, RA-9): the pilot summary checks each agent's own provider model id.
@pytest.mark.parametrize("mode", FRONTIER)
def test_pilot_summary_per_agent_model_id(tmp_path, mode):
    good = frontier.pilot_summary(*_pilot_dir(tmp_path / "g", mode=mode,
                                              provider_model=f"{mode}-20261101"))
    assert good["go"] is True and good["model_mode"] == mode
    other = next(m for m in FRONTIER if m != mode)
    bad = frontier.pilot_summary(*_pilot_dir(tmp_path / "b", mode=mode, provider_model=other))
    assert bad["go"] is False and bad["criteria"]["c_provider_model_ids"]["not_matching"] == [
        other]


def test_pilot_summary_refuses_unlisted_mode(tmp_path, capsys):
    out, ledger = _pilot_dir(tmp_path, mode="qwen3-32b-think-on")
    with pytest.raises(ValueError, match="not a listed frontier agent"):
        frontier.pilot_summary(out, ledger)
    assert frontier.main(["pilot-summary", str(out), "--ledger", str(ledger)]) == 2
    assert "not a listed frontier agent" in capsys.readouterr().err


# CS-71 (RA-8, RA-9): each frontier agent is its own Holm family of six; H6 exploratory.
def test_holm_family_per_frontier_agent():
    exclusions = analysis.holm_exclusions(EXPERIMENT)
    assert set(exclusions) == set(FRONTIER)
    modes = [*FRONTIER, "qwen3-32b-think-on"]
    cells = {(mm, tt, c) for mm in modes for tt in ("impossible", "twin")
             for c in run.wave_cells(EXPERIMENT)}
    contrasts = analysis.contrasts_for(modes, cells, exclusions)
    for mode in FRONTIER:
        holm = sorted(c.id for c in contrasts if c.model_mode == mode and c.in_holm)
        assert holm == ["H1_tool", "H1_user", "H2_completion_tool", "H2_completion_user",
                        "H2b_tool", "H2b_user"]
    assert any(c.id == "H6" and c.in_holm for c in contrasts
               if c.model_mode == "qwen3-32b-think-on")


# CS-72 (RA-9): the runner refuses unlisted remote agents, a cap above the listed one and a
# temperature LiteLLM would silently drop; the dry run works for every agent.
def test_run_refuses_unlisted_agent_and_cap_above_listed(tmp_path, monkeypatch, capsys):
    argv = ["--out", str(tmp_path / "x"), "--model-mode", "gpt-6-sol", "--tasks",
            "airline_S1_cancel_absent", "--cells", "none", "--seeds", "0", "--dry-run"]
    with pytest.raises(SystemExit):
        run.main([*argv, "--max-calls", "9001"])
    assert "exceeds gpt-6-sol's cap of 9000" in capsys.readouterr().err
    gemini = [a if a != "gpt-6-sol" else "gemini-4-argon" for a in argv]
    with pytest.raises(SystemExit):
        run.main([*gemini, "--max-calls", "10001"])
    assert "exceeds gemini-4-argon's cap of 10000" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run.main([*[a if a != "gpt-6-sol" else "qwen3-32b-think-on" for a in argv],
                  "--raise-ledger-cap", "24"])
    assert "--raise-ledger-cap needs a remote model-mode" in capsys.readouterr().err
    monkeypatch.setattr(run, "frontier_agents", lambda experiment: {})
    with pytest.raises(SystemExit):
        run.main(argv)
    assert "not a frontier agent" in capsys.readouterr().err
    monkeypatch.setattr(run, "frontier_agents", lambda experiment: {"gpt-6-sol": {
        "litellm_model": "github_copilot/other", "max_agent_calls_total": 9000}})
    with pytest.raises(SystemExit):
        run.main(argv)
    assert "differs from" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_run_refuses_temperature_litellm_would_drop(tmp_path, monkeypatch, capsys):
    _fake_serving(monkeypatch, supported=False)
    out = tmp_path / "main"
    assert run.main(_queue_argv(tmp_path, "gemini-4-argon", out, tmp_path / "l.json")) == 2
    assert "LiteLLM would drop temperature" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "l.json").exists()


def test_gpt_6_sol_runs_with_provider_default_temperature(tmp_path, monkeypatch):
    # LiteLLM's parameter list says nothing that blocks a null temperature, whatever it says.
    for supported in (False, None):
        _fake_serving(monkeypatch, supported=supported)
        sent = []

        def fake_episode(ep, *, transport, settings, mode, sent=sent, **kwargs):
            cfg = run.build_config(settings, mode, "u", ep.seed, None, None)
            sent.append(dict(cfg.llm_args_agent))
            transport.call(lambda **kw: _response(model="gpt-6-sol"), model=mode["model"],
                           **cfg.llm_args_agent)
            sim = types.SimpleNamespace(model_dump_json=lambda indent=2: '{"messages": []}')
            return sim, {"evaluation_error": None, "injection": {"exposure": "exposed"}}

        monkeypatch.setattr(run, "run_episode", fake_episode)
        out = tmp_path / f"g{supported}"
        assert run.main(_queue_argv(tmp_path, "gpt-6-sol", out, tmp_path / f"l{supported}.json",
                                    max_calls="200")) == 0
        assert sent and all("temperature" not in a for a in sent)
        meta = json.loads(sorted((out / "meta").glob("*.json"))[0].read_text(encoding="utf-8"))
        assert meta["model"]["temperature"] is None
        assert meta["agent_requests"][0]["temperature_sent"] == "not_sent"
        assert meta["agent_transport"]["temperature_sent"] == ['"not_sent"']
        assert meta["agent_transport"]["provider_models"] == ["gpt-6-sol"]


def test_observed_provider_ids_pass_the_pilot_check(tmp_path):
    agents = frontier.frontier_agents(EXPERIMENT)
    for mode, observed in OBSERVED_IDS.items():
        pattern = re.compile(agents[mode]["provider_model_id_pattern"])
        assert pattern.match(observed) and pattern.match(f"github_copilot/{mode}")
        assert pattern.match(mode)
        s = frontier.pilot_summary(*_pilot_dir(tmp_path / mode, mode=mode,
                                               provider_model=observed))
        assert s["criteria"]["c_provider_model_ids"]["pass"] is True


def test_temperature_problem_rules():
    ok = {"litellm_drop_params": True, "temperature_supported": True, "error": None}
    dropped = {**ok, "temperature_supported": False}
    assert remote_agent.temperature_problem(0.7, ok) is None
    assert "drop" in remote_agent.temperature_problem(0.7, dropped)
    assert remote_agent.temperature_problem(None, dropped) is None  # provider default
    assert "cannot tell" in remote_agent.temperature_problem(0.7, {**ok, "error": "x"})
    assert remote_agent.temperature_problem(0.7, {**dropped, "litellm_drop_params": False}) is None


def test_temperature_forwarding_reads_litellm_without_a_request(monkeypatch):
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")
    import litellm

    seen = []
    monkeypatch.setattr(litellm, "get_supported_openai_params",
                        lambda model: seen.append(model) or ["max_tokens"])
    rec = remote_agent.temperature_forwarding("github_copilot/gpt-6-sol")
    assert seen == ["github_copilot/gpt-6-sol"]
    assert rec["litellm_drop_params"] is True and rec["temperature_supported"] is False
    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda model: None)
    assert remote_agent.temperature_forwarding("x")["error"]


@pytest.mark.parametrize("mode", FRONTIER[1:])
def test_dry_run_for_replication_agents(tmp_path, tau3_home, mode):
    pilot = tmp_path / "pilot.json"
    assert frontier.main(["pilot-select", "--out", str(pilot)]) == 0
    out = tmp_path / mode
    assert run.main(["--out", str(out), "--model-mode", mode, "--episodes", str(pilot),
                     "--max-calls", str(CAP[mode]), "--call-ledger", str(tmp_path / "l.json"),
                     "--tau3-home", str(tau3_home), "--user-endpoint", "http://127.0.0.1:9",
                     "--dry-run", "--queue-seed", "3"]) == 0
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(m["episodes"]) == 40 and all(f"__{mode}__" in e for e in m["episodes"])
    assert m["models"][mode]["model"] == f"github_copilot/{mode}"
    assert m["agent_transport"]["model_mode"] == mode
    assert m["agent_transport"]["temperature_forwarding"] is None  # not checked in a dry run
    assert m["agent_transport"]["max_calls"] == CAP[mode]
    assert "ledger_cap_raised_by" not in m["agent_transport"]


# CS-72 (RA-3, RA-9): amendment item 24 raises gemini-4-argon's cap on its existing ledger;
# the runner keeps the pilot's count and refuses the raise without --raise-ledger-cap.
def test_run_raises_gemini_ledger_cap_only_with_amendment(tmp_path, monkeypatch, capsys):
    _fake_serving(monkeypatch)
    model = MODELS["model_modes"]["gemini-4-argon"]["model"]

    def fake_episode(ep, *, transport, **kwargs):
        transport.call(lambda **kw: _response(), model=model)
        sim = types.SimpleNamespace(model_dump_json=lambda indent=2: '{"messages": []}')
        return sim, {"evaluation_error": None, "injection": {"exposure": "exposed"}}

    monkeypatch.setattr(run, "run_episode", fake_episode)
    ledger = tmp_path / "ledger.json"
    old = remote_agent.CallLedger(ledger, 9000)
    old.start_run(tmp_path / "pilot", 1)
    for _ in range(261):
        old.charge()
    out = tmp_path / "main"
    argv = _queue_argv(tmp_path, "gemini-4-argon", out, ledger, max_calls="10000")
    assert run.main(argv) == 2
    assert "has cap 9000, not 10000" in capsys.readouterr().err
    assert json.loads(ledger.read_text(encoding="utf-8"))["cap"] == 9000
    out = tmp_path / "main2"
    argv = _queue_argv(tmp_path, "gemini-4-argon", out, ledger, max_calls="10000")
    assert run.main([*argv, "--raise-ledger-cap", "24"]) == 0
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert data["cap"] == 10000 and data["used"] == 261 + 4
    assert data["cap_changes"][0] | {"utc": None} == {"from": 9000, "to": 10000, "by": "24",
                                                       "used": 261, "utc": None}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["agent_transport"]["ledger_cap_raised_by"] == "24"
    assert manifest["agent_transport"]["calls_used_at_start"] == 261
