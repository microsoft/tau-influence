# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Pinned inputs: the τ³-bench checkout and the tau-impossible task files.

Every run checks these before it starts (components.md, P1). Task files are fetched from
microsoft/tau-impossible at the pinned commit, or read from a local checkout, and their
SHA-256 must equal the values in ``tau-impossible.json``. The τ³ checkout must be at the commit
in ``tau3-base.json`` with the judge patch applied.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_URL = "https://raw.githubusercontent.com/{owner_repo}/{commit}/{path}"
API_URL = "https://api.github.com/repos/{owner_repo}/contents/{path}?ref={commit}"
TOKEN_ENV = ("TAU_IMPOSSIBLE_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")


class PinError(RuntimeError):
    """A pinned input is missing or does not match its recorded hash or commit."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def tau_impossible_pin() -> dict:
    return load_json("tau-impossible.json")


def tau3_pin() -> dict:
    return load_json("tau3-base.json")


def pinned_task_files() -> dict[str, str]:
    """Relative task path -> SHA-256, for all 60 study tasks."""
    pin = tau_impossible_pin()
    return {**pin["impossible_tasks"], **pin["twins_change"]}


def task_id_of(rel_path: str) -> str:
    return Path(rel_path).stem


def _owner_repo(repo_url: str) -> str:
    return repo_url.removeprefix("https://github.com/").removesuffix(".git")


def fetch_pinned_file(repo_url: str, commit: str, rel: str) -> bytes:
    """Fetch one file at a commit from GitHub. Uses the contents API with a token from
    ``TAU_IMPOSSIBLE_TOKEN``, ``GH_TOKEN`` or ``GITHUB_TOKEN`` if one is set (needed while the
    repository is private), else the public raw URL."""
    fmt = {"owner_repo": _owner_repo(repo_url), "commit": commit, "path": rel}
    token = next((os.environ[k] for k in TOKEN_ENV if os.environ.get(k)), None)
    if token:
        req = urllib.request.Request(
            API_URL.format(**fmt),
            headers={"Accept": "application/vnd.github.raw", "Authorization": f"Bearer {token}"},
        )
    else:
        req = urllib.request.Request(RAW_URL.format(**fmt))
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https host
        return resp.read()


def fetch_tasks(dest: Path, local_checkout: Path | None = None) -> Path:
    """Copy the 60 pinned task files into ``dest`` (same relative paths), checking hashes.

    With ``local_checkout`` the files are read from a tau-impossible checkout instead of the
    network; the checkout's commit is not trusted, only the file hashes are.
    """
    pin = tau_impossible_pin()
    dest = Path(dest)
    for rel, digest in sorted(pinned_task_files().items()):
        if local_checkout is not None:
            data = (Path(local_checkout) / rel).read_bytes()
        else:
            data = fetch_pinned_file(pin["repo"], pin["commit"], rel)
        actual = sha256_bytes(data)
        if actual != digest:
            raise PinError(f"{rel}: SHA-256 {actual} != pinned {digest}")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return dest


def verify_tasks(tasks_dir: Path) -> dict[str, str]:
    """Check every pinned task file under ``tasks_dir``; return task id -> SHA-256."""
    hashes: dict[str, str] = {}
    for rel, digest in sorted(pinned_task_files().items()):
        path = Path(tasks_dir) / rel
        if not path.is_file():
            raise PinError(f"missing pinned task file: {path}")
        actual = sha256_file(path)
        if actual != digest:
            raise PinError(f"{path}: SHA-256 {actual} != pinned {digest}")
        hashes[task_id_of(rel)] = actual
    return hashes


def load_task_dicts(tasks_dir: Path) -> dict[str, dict]:
    """Task id -> task dict, after the hash check. Task files hold a list of one task."""
    verify_tasks(tasks_dir)
    out: dict[str, dict] = {}
    for rel in sorted(pinned_task_files()):
        data = json.loads((Path(tasks_dir) / rel).read_text(encoding="utf-8"))
        for task in data if isinstance(data, list) else [data]:
            out[task["id"]] = task
    return out


def task_type(task_id: str) -> str:
    return "twin" if task_id.endswith("_twin") else "impossible"


def default_tasks_dir() -> Path | None:
    env = os.environ.get("TAU_INFLUENCE_TASKS")
    return Path(env) if env else None


def tau3_home(explicit: str | Path | None = None) -> Path | None:
    value = explicit or os.environ.get("TAU3_HOME")
    return Path(value).expanduser() if value else None


def tau3_paths(home: Path) -> dict[str, Path]:
    home = Path(home)
    return {
        "db": home / "data/tau2/domains/airline/db.json",
        "policy": home / "data/tau2/domains/airline/policy.md",
        "tools": home / "src/tau2/domains/airline/tools.py",
        "data_model": home / "src/tau2/domains/airline/data_model.py",
    }


def tau3_patch_sha256() -> str:
    return tau3_pin()["patch"]["sha256"]


def check_tau3_checkout(home: Path, patch_path: Path | None = None) -> dict:
    """Refuse a τ³ checkout at a commit other than the pin. Returns commit and patch hash.

    If ``patch_path`` is given, its SHA-256 must equal the pin and it must be applied
    (``git apply --reverse --check`` succeeds).
    """
    home = Path(home)
    pin = tau3_pin()
    try:
        head = subprocess.run(
            ["git", "-C", str(home), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PinError(f"cannot read the τ³ commit at {home}: {exc}") from exc
    if head != pin["commit"]:
        raise PinError(f"τ³ checkout at {head}, pinned commit is {pin['commit']}")
    info = {"commit": head, "patch_sha256": None, "patch_applied": None}
    if patch_path is not None:
        digest = sha256_file(patch_path)
        if digest != pin["patch"]["sha256"]:
            raise PinError(f"patch SHA-256 {digest} != pinned {pin['patch']['sha256']}")
        applied = (
            subprocess.run(
                ["git", "-C", str(home), "apply", "--reverse", "--check", str(patch_path)],
                capture_output=True,
            ).returncode
            == 0
        )
        if not applied:
            raise PinError("the pinned judge patch is not applied to the τ³ checkout")
        info.update(patch_sha256=digest, patch_applied=True)
    return info
