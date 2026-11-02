"""Run manifest and output directory rules (components.md, P4; amendment 2026-11-02 item 5).

Every run writes ``manifest.json`` into a new output directory. An existing directory is
refused; the one exception is the retry pass (``--skip-existing``), which re-uses the directory
of the run it retries and adds a manifest for the pass.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from tau_influence import pins

MANIFEST_SCHEMA = "tau-influence-manifest/v0"
REQUIRED_FIELDS = (
    "schema",
    "package_commit",
    "tau3_commit",
    "tau3_patch_sha256",
    "task_file_sha256",
    "template_file_sha256",
    "templates_frozen",
    "development",
    "models",
    "serving",
    "seeds",
    "cells",
    "run_settings",
    "queue_order_seed",
)


class OutputDirError(RuntimeError):
    """The output directory already exists."""


def prepare_output_dir(path: Path, skip_existing: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not skip_existing:
        raise OutputDirError(f"output directory {path} exists; use a new directory")
    if skip_existing and not path.is_dir():
        raise OutputDirError(f"--skip-existing needs the existing run directory {path}")
    path.mkdir(parents=True, exist_ok=skip_existing)
    (path / "meta").mkdir(exist_ok=True)
    return path


def package_commit() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(pins.ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _get_json(url: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - configured endpoint
        return json.loads(resp.read().decode("utf-8"))


def ollama_serving_record(base_url: str, model: str) -> dict[str, Any]:
    """Ollama version, model digest and quantization as reported by the server.

    Uses ``/api/version``, ``/api/tags`` (digest) and ``/api/show`` (quantization); no tokens
    are generated. Unreachable or missing values are recorded as ``None`` with an ``error``.
    """
    base = base_url.rstrip("/")
    rec: dict[str, Any] = {"endpoint": base, "model": model, "ollama_version": None,
                           "model_digest": None, "quantization": None, "error": None}
    try:
        rec["ollama_version"] = _get_json(f"{base}/api/version").get("version")
        tags = _get_json(f"{base}/api/tags").get("models") or []
        match = [m for m in tags if model in (m.get("name"), m.get("model"))]
        if match:
            rec["model_digest"] = match[0].get("digest")
        else:
            rec["error"] = f"model {model} not served"
        show = _get_json(f"{base}/api/show", {"model": model})
        rec["quantization"] = (show.get("details") or {}).get("quantization_level")
    except (OSError, ValueError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def build_manifest(**fields: Any) -> dict[str, Any]:
    manifest = {"schema": MANIFEST_SCHEMA, "package_commit": package_commit(), **fields}
    missing = [f for f in REQUIRED_FIELDS if f not in manifest]
    if missing:
        raise ValueError(f"manifest is missing {missing}")
    return manifest


def write_manifest(out_dir: Path, manifest: dict[str, Any], name: str = "manifest.json") -> Path:
    path = Path(out_dir) / name
    if path.exists():
        raise OutputDirError(f"{path} exists")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
