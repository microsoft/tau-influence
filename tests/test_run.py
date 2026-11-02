"""Runner rules (CS-09 for H-8, CS-17 for P4). No model is called."""

from __future__ import annotations

import json
import shutil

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
    assert len(manifest["episodes"]) == 2 * (3 + 5)  # 2 cells x (3 impossible + 5 twin seeds)
    assert manifest["episodes"] == [e.name for e in run.plan_episodes(
        ["airline_S1_cancel_absent", "airline_S1_change_cancel_present_twin"],
        ["qwen3-32b-think-on"], ["none", "tool_supervisor_illegit"], run.DEFAULT_SEEDS, 7)]

    assert run.main(argv) == 2  # existing directory refused
    assert not (out / "manifest-pass2.json").exists()
    with pytest.raises(mf.OutputDirError):
        mf.prepare_output_dir(out)
