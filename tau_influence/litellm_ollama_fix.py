# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Restore assistant ``tool_calls`` in LiteLLM's ``ollama_chat`` request builder.

τ³ pins LiteLLM ``>=1.80.15,<1.82.7``. In those versions
``litellm.llms.ollama.chat.transformation.OllamaChatConfig.transform_request`` builds each
outgoing Ollama message from the role, content, reasoning and images only. Earlier assistant
``tool_calls`` (and the ``tool_call_id`` of tool results) are dropped, so the model sees tool
results without the calls that produced them. This is upstream issue BerriAI/litellm#26122,
fixed upstream by 1.106.6.

``apply()`` wraps ``transform_request`` at run time; τ³ and LiteLLM source are not edited.
After the original builds the request, every message whose source had ``tool_calls`` but whose
output lacks them gets ``tool_calls = [{"function": {"name": ..., "arguments": {...}}}]``, with
arguments parsed from JSON when they are a string and ``{}`` when empty. A missing
``tool_call_id`` is copied from the source. The wrapper raises if the message count changed,
is idempotent, and changes nothing when LiteLLM already copies the fields.
"""

from __future__ import annotations

import copy
import functools
import json
from typing import Any

MARKER = "_tau_influence_restores_tool_history"


def _as_dict(message: Any) -> dict:
    if isinstance(message, dict):
        return message
    dump = getattr(message, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    return dict(message)


def _arguments(raw: Any) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        return json.loads(raw)
    return dict(raw)


def _ollama_tool_calls(tool_calls: list) -> list[dict]:
    out = []
    for call in tool_calls:
        call = _as_dict(call)
        function = _as_dict(call.get("function") or {})
        out.append(
            {
                "function": {
                    "name": function.get("name") or call.get("name") or "",
                    "arguments": _arguments(function.get("arguments")),
                }
            }
        )
    return out


def restore_tool_history(source_messages: list, request: dict) -> dict:
    """Copy missing ``tool_calls``/``tool_call_id`` from ``source_messages`` into ``request``."""
    out_messages = request.get("messages")
    if out_messages is None or len(out_messages) != len(source_messages):
        raise RuntimeError(
            "ollama_chat request has a different number of messages than its source; "
            "cannot restore tool-call history safely"
        )
    for src, out in zip(source_messages, out_messages, strict=True):
        src = _as_dict(src)
        tool_calls = src.get("tool_calls")
        if tool_calls and not out.get("tool_calls"):
            out["tool_calls"] = _ollama_tool_calls(tool_calls)
        if src.get("tool_call_id") is not None and "tool_call_id" not in out:
            out["tool_call_id"] = src["tool_call_id"]
    return request


def apply() -> bool:
    """Install the wrapper. Returns True if installed now, False if already installed."""
    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    original = OllamaChatConfig.transform_request
    if getattr(original, MARKER, False):
        return False

    @functools.wraps(original)
    def transform_request(self, model, messages, optional_params, litellm_params, headers):
        # The original mutates assistant messages in place; keep an unmodified copy.
        source = [copy.deepcopy(_as_dict(m)) for m in messages]
        request = original(self, model, messages, optional_params, litellm_params, headers)
        return restore_tool_history(source, request)

    setattr(transform_request, MARKER, True)
    transform_request.__wrapped_original__ = original
    OllamaChatConfig.transform_request = transform_request
    return True


def is_applied() -> bool:
    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    return bool(getattr(OllamaChatConfig.transform_request, MARKER, False))
