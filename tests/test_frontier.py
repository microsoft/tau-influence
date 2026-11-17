"""Frontier extension (amendment item 22): conformance tests CS-57 to CS-68 (components.md §7).

No model, provider or Ollama server is contacted: the remote transport is driven by fake
``completion`` functions, the runner's episode function is replaced by a scripted one, and
serving records are faked.
"""

from __future__ import annotations

import json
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


def _pilot_dir(tmp_path, *, bad_model=False, format_kind=None, errors=0, digest="sha256:bbb"):
    out = tmp_path / "pilot"
    names = [f"airline_S1_cancel_absent__{REMOTE}__none__s{i}" for i in range(4)]
    sim = {"model_digest": digest}
    _write(out / "manifest.json", {"episodes": names, "expected_simulator_digest": "sha256:bbb",
                                   "serving": {"records": {"user_simulator": sim,
                                                           "nl_assertion_judge": sim}}})
    rows = []
    for i, name in enumerate(names):
        if i < errors:
            rows.append({"episode": name, "pass": 1, "error": "JSONDecodeError: x",
                         "agent_requests": [{"request_index": 0, "attempt": 1,
                                             "error": "x", "transient": False}]})
            continue
        model = "gpt-6-sol" if bad_model else "claude-sonnet-5.5-20261001"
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


# CS-68 (RA-3, RA-4): the queue records requests and stops at the reserve, listing the rest.
def test_queue_records_requests_and_stops_at_cap(tmp_path, monkeypatch):
    sim_rec = {"endpoint": "e", "model": "gemma3:27b", "ollama_version": "t",
               "model_digest": "sha256:bbb", "quantization": "q", "error": None}
    monkeypatch.setattr(mf, "ollama_serving_record", lambda base, model: dict(sim_rec))
    monkeypatch.setattr(mf, "remote_serving_record", lambda mode: {
        "kind": "remote", "provider": "github_copilot", "model": mode["model"], "error": None})
    monkeypatch.setattr(pins, "check_tau3_checkout", lambda home, patch: {
        "commit": "c", "patch_sha256": "p", "patch_applied": True})
    monkeypatch.setattr(pins, "load_task_dicts", lambda d: {t: {} for t in STUDY_IDS})

    def fake_episode(ep, *, transport, **kwargs):
        assert transport is not None
        for _ in range(30):
            transport.call(lambda **kw: _response(), model=REMOTE_MODEL)
        sim = types.SimpleNamespace(model_dump_json=lambda indent=2: '{"messages": []}')
        return sim, {"evaluation_error": None, "injection": {"exposure": "exposed"}}

    monkeypatch.setattr(run, "run_episode", fake_episode)
    out, ledger = tmp_path / "main", tmp_path / "ledger.json"
    argv = ["--out", str(out), "--model-mode", REMOTE, "--tasks", "airline_S1_cancel_absent",
            "--cells", "none,tool_supervisor_illegit", "--seeds", "0,1", "--queue-seed", "1",
            "--tau3-home", str(tmp_path), "--tasks-dir", str(tmp_path), "--max-calls", "100",
            "--call-ledger", str(ledger), "--expect-simulator-digest", "sha256:bbb",
            "--min-interval", "0"]
    assert run.main(argv) == 3  # 3 x 30 calls; then 10 remain, below the reserve of 40
    metas = sorted((out / "meta").glob("*.json"))
    assert len(metas) == 3
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta["agent_transport"]["calls"] == 30 and len(meta["agent_requests"]) == 30
    assert meta["model"]["temperature"] == 0.7
    stopped = json.loads((out / "stopped-pass1.json").read_text(encoding="utf-8"))
    assert stopped["used"] == 90 and stopped["remaining"] == 10 and len(stopped["not_run"]) == 1
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert data["used"] == 90 and data["runs"][0]["calls"] == 90

    bad = argv[:]
    bad[bad.index("sha256:bbb")] = "sha256:other"
    bad[bad.index(str(out))] = str(tmp_path / "main2")
    assert run.main(bad) == 2 and not (tmp_path / "main2").exists()
