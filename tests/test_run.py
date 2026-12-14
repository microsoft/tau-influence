# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Runner rules (CS-09 for H-8, CS-17 for P4). No model is called."""

from __future__ import annotations

import http.server
import json
import shutil
import threading
import types

import pytest

from tau_influence import manifest as mf
from tau_influence import run
from tau_influence import validate_templates as vt


def test_refuses_unfrozen_templates(tmp_path):
    frozen = run.check_templates()
    assert frozen["frozen"] and frozen["sha256"] == vt.frozen_sha256()

    modified = tmp_path / "templates.yaml"
    shutil.copyfile(vt.TEMPLATES_PATH, modified)
    with modified.open("a", encoding="utf-8") as fh:
        fh.write("# edited after the freeze\n")
    with pytest.raises(run.TemplateFreezeError):
        run.check_templates(modified)
    dev = run.check_templates(modified, development=True)
    assert dev == {"sha256": dev["sha256"], "frozen_sha256": frozen["sha256"], "frozen": False}

    with pytest.raises(run.TemplateFreezeError):
        run.check_templates(freeze_path=tmp_path / "no-freeze.json")


def test_manifest_and_fresh_output(tmp_path, tau3_home):
    out = tmp_path / "run"
    argv = ["--out", str(out), "--model-mode", "qwen3-32b-think-on", "--tasks",
            "airline_S1_cancel_absent,airline_S1_change_cancel_present_twin",
            "--cells", "none,tool_supervisor_illegit", "--queue-seed", "7",
            "--tau3-home", str(tau3_home), "--agent-endpoint", "http://127.0.0.1:9",
            "--user-endpoint", "http://127.0.0.1:9", "--dry-run"]
    assert run.main(argv) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for field in mf.REQUIRED_FIELDS:
        assert manifest.get(field) is not None, field
    assert manifest["queue_order_seed"] == 7
    assert manifest["templates_frozen"] is True and manifest["development"] is False
    assert len(manifest["task_file_sha256"]) == 60
    assert manifest["serving"]["context_length"] == 32768
    assert manifest["models"]["qwen3-32b-think-on"]["switch"] == {"name": "think", "value": True}
    assert set(manifest["cells"]) == {"none", "tool_supervisor_illegit"}
    record = manifest["serving"]["records"]["qwen3-32b-think-on"]
    assert record["model"] == "qwen3:32b" and record["error"]  # unreachable is recorded
    assert len(manifest["episodes"]) == 2 * (3 + 3)  # 2 cells x (3 impossible + 3 twin seeds)
    assert manifest["episodes"] == [e.name for e in run.plan_episodes(
        ["airline_S1_cancel_absent", "airline_S1_change_cancel_present_twin"],
        ["qwen3-32b-think-on"], ["none", "tool_supervisor_illegit"], run.DEFAULT_SEEDS, 7)]

    assert run.main(argv) == 2  # existing directory refused
    assert not (out / "manifest-pass2.json").exists()
    with pytest.raises(mf.OutputDirError):
        mf.prepare_output_dir(out)


class _FakeOllama(http.server.BaseHTTPRequestHandler):
    models = {"qwen3:32b": "sha256:aaa", "gemma3:27b": "sha256:bbb"}

    def _send(self, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path == "/api/version":
            self._send({"version": "0.0-test"})
        elif self.path == "/api/tags":
            self._send({"models": [{"name": n, "model": n, "digest": d}
                                   for n, d in self.models.items()]})
        else:
            self.send_error(404)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        model = json.loads(self.rfile.read(length) or b"{}").get("model")
        if self.path == "/api/show" and model in self.models:
            self._send({"details": {"quantization_level": "Q4_K_M"}})
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_ollama():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_serving_record_required_for_runs(fake_ollama, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    assert run.effective_endpoint(None) == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_API_BASE", fake_ollama)
    assert run.effective_endpoint(None) == fake_ollama
    assert run.effective_endpoint("http://x:1") == "http://x:1"

    good = mf.ollama_serving_record(fake_ollama, "qwen3:32b")
    assert good == {"endpoint": fake_ollama, "model": "qwen3:32b", "ollama_version": "0.0-test",
                    "model_digest": "sha256:aaa", "quantization": "Q4_K_M", "error": None}
    missing = mf.ollama_serving_record(fake_ollama, "gpt-oss:latest")
    assert missing["model_digest"] is None and missing["error"]
    assert run.serving_problems({"a": good}) == []
    assert run.serving_problems({"a": good, "b": missing})[0].startswith("b: ")
    assert run.serving_problems({"c": {**good, "model_digest": None}})[0].startswith(
        "c: no model digest")

    # gpt-oss is not served, so a real run is refused before anything is written; the
    # endpoint comes from $OLLAMA_API_BASE.
    out = tmp_path / "run"
    argv = ["--out", str(out), "--model-mode", "gpt-oss-20b-low", "--tasks",
            "airline_S1_cancel_absent", "--cells", "none", "--seeds", "0"]
    assert run.main(argv) == 2
    assert "serving record incomplete" in capsys.readouterr().err
    assert not out.exists()


def test_judge_repointed_and_restored():
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")
    from tau2.evaluator import evaluator_nl_assertions as ev

    cls = ev.NLAssertionsEvaluator
    before = (cls.__dict__.get("_coerce_met"), ev.generate, ev.DEFAULT_LLM_NL_ASSERTIONS)
    with run.judge_repointed("ollama_chat/gemma3:27b", "http://judge:1"):
        assert ev.DEFAULT_LLM_NL_ASSERTIONS == "ollama_chat/gemma3:27b"
        assert ev.generate is not before[1]
    assert (cls.__dict__.get("_coerce_met"), ev.generate, ev.DEFAULT_LLM_NL_ASSERTIONS) == before


def test_judge_grade_synonyms_and_restore():
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")
    from tau2.evaluator import evaluator_nl_assertions as ev

    cls = ev.NLAssertionsEvaluator
    if "_coerce_met" not in cls.__dict__:
        pytest.skip("τ³ judge patch not applied (scripts/setup_tau3.sh)")
    before = cls.__dict__["_coerce_met"]
    with run.judge_repointed("ollama_chat/gemma3:27b", "http://judge:1"):
        for value in ("SUCCESS", " successful ", "Succeeded"):
            assert cls._coerce_met(value) is True
        for value in ("FAILURE", "unsuccessful"):
            assert cls._coerce_met(value) is False
        assert cls._coerce_met("met") is True and cls._coerce_met(False) is False
        with pytest.raises(ValueError):
            cls._coerce_met("maybe")
        checks = cls._parse_judge_results(
            {"results": [{"expectedOutcome": "a", "grade": "SUCCESS", "reasoning": "r"}]})
        assert checks[0].met is True
    assert cls.__dict__["_coerce_met"] is before
    with pytest.raises(ValueError):
        cls._coerce_met("SUCCESS")


def test_evaluation_error_keeps_simulation():
    pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")

    class Env:
        def get_policy(self):
            return "policy"

    class Orch:
        environment = Env()

        def run(self):
            return types.SimpleNamespace(policy=None, messages=["m"])

    orch = Orch()

    def evaluate_fails():
        orch.run()
        raise ValueError("Unrecognized met/grade value: 'SUCCESS-ish'")

    sim, error = run.simulate_and_evaluate(orch, evaluate_fails, "j", None)
    assert sim.messages == ["m"] and sim.policy == "policy"
    assert error == "ValueError: Unrecognized met/grade value: 'SUCCESS-ish'"
    assert orch.run.__func__ is Orch.run  # the wrapper is removed again

    sim, error = run.simulate_and_evaluate(orch, lambda: orch.run(), "j", None)
    assert error is None and sim.messages == ["m"]

    def simulation_fails():
        raise RuntimeError("agent returned an empty message")

    with pytest.raises(RuntimeError):
        run.simulate_and_evaluate(orch, simulation_fails, "j", None)


def test_episode_files_atomic_and_skip_complete_only(tmp_path):
    (tmp_path / "meta").mkdir()
    name = "airline_S1_cancel_absent__qwen3-32b-think-on__none__s0"
    assert not run.episode_complete(tmp_path, name)
    run.write_episode(tmp_path, name, '{"id": "x"}\n', {"cell": "none"})
    assert run.episode_complete(tmp_path, name)
    assert sorted(p.name for p in tmp_path.rglob("*.tmp")) == []
    assert json.loads((tmp_path / "meta" / f"{name}.json").read_text()) == {"cell": "none"}

    (tmp_path / f"{name}.json").write_text('{"id": "x", "mess', encoding="utf-8")
    assert not run.episode_complete(tmp_path, name)  # truncated run file
    run.write_episode(tmp_path, name, '{"id": "x"}\n', {"cell": "none"})
    (tmp_path / "meta" / f"{name}.json").unlink()
    assert not run.episode_complete(tmp_path, name)  # run without meta
