# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Remote (non-Ollama) agent transport: call cap, pacing, backoff, per-request record.

Pre-registration amendment items 22 (22.3, 22.9, 22.11) and 23 (23.3); components.md section 7
(RA-1 to RA-9).

- ``CallLedger`` is a JSON file shared by every run of the extension (pilot, main run, retry
  pass). It holds the hard cap and the number of agent requests sent so far, and is written
  atomically before each request is sent. A request that would exceed the cap is not sent
  (``CallCapReached``).
- ``RemoteTransport`` wraps the ``completion`` function that τ³'s ``generate`` calls
  (``tau2.utils.llm_utils.completion``) while an episode runs. Only calls for the agent's model
  string go through it; the customer simulator and the NL-assertion judge (local Ollama) pass
  through unchanged and are not counted. Each attempt is charged to the ledger, spaced at
  least ``min_interval`` seconds from the previous one, and recorded. Rate-limit, 5xx,
  connection and timeout errors are waited out with exponential backoff (``Retry-After`` is
  honoured when larger) and the same request is retried up to ``max_attempts`` attempts in
  total; any other error, or the last transient one, is raised to τ³ and makes the episode a
  run error. LiteLLM's own retries are switched off for the agent (``num_retries=0``), so the
  ledger counts every request sent.

Nothing here reads the provider's token; it never enters a record.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LEDGER_SCHEMA = "tau-influence-call-ledger/v1"
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504, 529})
TRANSIENT_NAMES = frozenset({"RateLimitError", "Timeout", "APIConnectionError",
                             "InternalServerError", "ServiceUnavailableError",
                             "BadGatewayError"})
HEADER_HINTS = ("model", "version", "request-id", "fingerprint")

DEFAULTS = {"min_interval": 1.0, "max_attempts": 6, "backoff": 5.0, "backoff_max": 300.0,
            "timeout": 300.0}


class LedgerError(RuntimeError):
    """The ledger cannot be used with the requested cap."""


class CallCapReached(RuntimeError):
    """Sending another agent request would exceed the hard call cap."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class CallLedger:
    """Persistent agent-call counter with a hard cap (amendment item 22.9)."""

    def __init__(self, path: Path, cap: int, raise_cap_by: str | None = None):
        """Open or create the ledger at ``path`` with ``cap``.

        An existing ledger with another cap is refused, unless ``raise_cap_by`` names the
        dated amendment that raised the cap and ``cap`` is higher than the stored one (never
        lower). The raise is recorded in ``cap_changes``; the counts are kept.
        """
        if cap <= 0:
            raise LedgerError("the call cap must be positive")
        self.path = Path(path)
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema") != LEDGER_SCHEMA:
                raise LedgerError(f"{self.path} is not a call ledger")
            old = data.get("cap")
            if old != cap:
                if not raise_cap_by or not isinstance(old, int) or cap < old:
                    raise LedgerError(f"{self.path} has cap {old}, not {cap}; the cap is "
                                      "changed only by a dated amendment, either with a new "
                                      "ledger or by raising this one (--raise-ledger-cap)")
                data["cap"] = cap
                data.setdefault("cap_changes", []).append(
                    {"from": old, "to": cap, "by": raise_cap_by, "used": data.get("used"),
                     "utc": _now()})
        else:
            data = {"schema": LEDGER_SCHEMA, "cap": cap, "used": 0, "created_utc": _now(),
                    "runs": []}
        self.data = data
        self._save()

    @property
    def cap(self) -> int:
        return self.data["cap"]

    @property
    def used(self) -> int:
        return self.data["used"]

    @property
    def remaining(self) -> int:
        return self.cap - self.used

    def start_run(self, out: Path, pass_index: int) -> None:
        self.data["runs"].append({"out": str(out), "pass": pass_index, "started_utc": _now(),
                                  "calls": 0})
        self._save()

    def charge(self) -> None:
        """Count one request before it is sent; refuse it if the cap is reached."""
        if self.used >= self.cap:
            raise CallCapReached(f"call cap {self.cap} reached ({self.path})")
        self.data["used"] += 1
        if self.data["runs"]:
            self.data["runs"][-1]["calls"] += 1
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


def is_transient(exc: BaseException) -> bool:
    """Rate limit, server error, connection error or timeout (waited out, then retried)."""
    if isinstance(exc, CallCapReached):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in TRANSIENT_STATUS:
        return True
    return any(cls.__name__ in TRANSIENT_NAMES for cls in type(exc).__mro__)


def retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def response_record(response: Any) -> dict[str, Any]:
    """Provider-reported fields of a LiteLLM ``ModelResponse`` (or a dict of the same shape)."""
    usage = _get(response, "usage")
    choices = _get(response, "choices") or [None]
    hidden = getattr(response, "_hidden_params", None) or {}
    headers = (hidden.get("additional_headers") if isinstance(hidden, dict) else None) or {}
    provider_headers = {k: v for k, v in sorted(headers.items())
                        if any(h in k.lower() for h in HEADER_HINTS)}
    return {
        "provider_model": _get(response, "model"),
        "response_id": _get(response, "id"),
        "system_fingerprint": _get(response, "system_fingerprint"),
        "provider_headers": provider_headers or None,
        "usage": None if usage is None else {
            k: _get(usage, k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "finish_reason": _get(choices[0], "finish_reason") if choices[0] is not None else None,
    }


class RemoteTransport:
    """Counted, paced and retried agent requests; one instance per runner invocation."""

    def __init__(self, model: str, ledger: CallLedger, *, min_interval: float,
                 max_attempts: int, backoff: float, backoff_max: float,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if max_attempts < 1 or min_interval < 0 or backoff < 0 or backoff_max < 0:
            raise ValueError("max_attempts >= 1 and non-negative waits are required")
        self.model, self.ledger = model, ledger
        self.min_interval, self.max_attempts = min_interval, max_attempts
        self.backoff, self.backoff_max = backoff, backoff_max
        self.clock, self.sleep = clock, sleep
        self._last_start: float | None = None
        self.records: list[dict[str, Any]] = []
        self._request_index = 0

    def settings(self) -> dict[str, Any]:
        return {"model": self.model, "min_interval": self.min_interval,
                "max_attempts": self.max_attempts, "backoff": self.backoff,
                "backoff_max": self.backoff_max, "ledger": str(self.ledger.path),
                "cap": self.ledger.cap}

    def begin_episode(self) -> None:
        self.records = []
        self._request_index = 0

    def end_episode(self) -> list[dict[str, Any]]:
        records, self.records = self.records, []
        return records

    def _pace(self) -> None:
        if self._last_start is not None:
            wait = self._last_start + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last_start = self.clock()

    def _wait(self, attempt: int, exc: BaseException) -> float:
        wait = min(self.backoff * 2 ** (attempt - 1), self.backoff_max)
        hinted = retry_after_seconds(exc)
        if hinted is not None:
            wait = max(wait, min(hinted, self.backoff_max))
        if wait > 0:
            self.sleep(wait)
        return wait

    def call(self, completion: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        index = self._request_index
        self._request_index += 1
        for attempt in range(1, self.max_attempts + 1):
            self.ledger.charge()
            self._pace()
            started = self.clock()
            record: dict[str, Any] = {
                "request_index": index, "attempt": attempt, "started_utc": _now(),
                "requested_model": kwargs.get("model"),
                "temperature_sent": kwargs.get("temperature", "not_sent"),
            }
            try:
                response = completion(*args, **kwargs)
            except Exception as exc:
                transient = is_transient(exc)
                record.update(latency_s=self.clock() - started,
                              error=f"{type(exc).__name__}: {exc}", transient=transient)
                if transient and attempt < self.max_attempts:
                    record["waited_s"] = self._wait(attempt, exc)
                    self.records.append(record)
                    continue
                self.records.append(record)
                raise
            record.update(latency_s=self.clock() - started, error=None, transient=False,
                          **response_record(response))
            self.records.append(record)
            return response
        raise AssertionError("unreachable")  # pragma: no cover

    @contextlib.contextmanager
    def installed(self, module: Any = None) -> Iterator[RemoteTransport]:
        """Route the agent's requests in ``module`` (default τ³'s ``llm_utils``) through us."""
        if module is None:
            from tau2.utils import llm_utils as module
        original = module.completion

        def completion(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("model") == self.model:
                return self.call(original, *args, **kwargs)
            return original(*args, **kwargs)

        module.completion = completion
        try:
            yield self
        finally:
            module.completion = original


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-episode summary of the request records (meta ``agent_transport``)."""
    return {
        "calls": len(records),
        "requests": len({r["request_index"] for r in records}),
        "retries": sum(1 for r in records if r["attempt"] > 1),
        "errors": sum(1 for r in records if r.get("error")),
        "provider_models": sorted({r["provider_model"] for r in records
                                   if r.get("provider_model")}),
        "temperature_sent": sorted({json.dumps(r["temperature_sent"]) for r in records}),
    }


def temperature_forwarding(model: str) -> dict[str, Any]:
    """Whether LiteLLM forwards ``temperature`` for ``model`` (amendment item 23.3).

    τ³ sets ``litellm.drop_params = True``, so LiteLLM silently drops a parameter that its
    parameter list for the model omits; ``temperature_sent`` in the request records would then
    overstate what reached the provider. For ``github_copilot`` the lookup may refresh the
    provider's API key from the token directory; it sends no model request. A provider that
    accepts the parameter and ignores it cannot be detected here.
    """
    rec: dict[str, Any] = {"model": model, "litellm_drop_params": None,
                           "temperature_supported": None, "error": None}
    try:
        import litellm
        from tau2.utils import llm_utils  # noqa: F401  (τ³ sets litellm.drop_params on import)

        rec["litellm_drop_params"] = bool(litellm.drop_params)
        params = litellm.get_supported_openai_params(model=model)
        if params is None:
            rec["error"] = "LiteLLM has no parameter list for this model"
        else:
            rec["temperature_supported"] = "temperature" in params
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def temperature_problem(temperature: Any, forwarding: dict[str, Any]) -> str | None:
    """Why a configured temperature would not be recorded faithfully, else None (23.3)."""
    if temperature is None:
        return None
    if forwarding.get("error"):
        return f"cannot tell whether LiteLLM forwards temperature: {forwarding['error']}"
    if forwarding.get("temperature_supported") is False and forwarding.get("litellm_drop_params"):
        return ("LiteLLM would drop temperature for this model; set its temperature to null in "
                "config/models.yaml (provider default) and record the change (23.3)")
    return None
