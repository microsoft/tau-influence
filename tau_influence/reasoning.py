# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Reasoning capture (components.md, component 2: R-1 to R-5).

Two sources are kept for every agent request, verbatim and separate from visible content and
tool calls:

- the raw Ollama ``/api/chat`` response body, taken inside LiteLLM's
  ``OllamaChatConfig.transform_response`` before LiteLLM edits it. With the pinned LiteLLM,
  that method renames ``message.thinking`` to ``reasoning_content`` and always reports
  ``finish_reason == "stop"``; the raw body keeps ``thinking``, ``done_reason`` and the token
  counts. The request body LiteLLM built is kept too, so the reasoning switch actually sent
  (``think``) is recorded per request (R-3);
- τ³'s ``AssistantMessage.raw_data`` (LiteLLM's response), whose
  ``choices[0].message.reasoning_content`` is the OpenAI-compatible field.

A gpt-oss analysis channel that reaches the visible content unparsed
(``<|channel|>analysis<|message|>...``) is also extracted. Each item is labelled ``present``,
``empty`` (field there, empty string) or ``absent`` (no field) and keeps a pointer: agent turn
index, message index in the native message list and source field name (R-2, R-4). Nothing is
summarised, truncated or normalised (R-5). ``absent`` and ``empty`` do not mean the model did
not reason.
"""

from __future__ import annotations

import copy
import functools
import re
import threading
from typing import Any

MARKER = "_tau_influence_captures_raw"
OLLAMA_FIELD = "ollama.message.thinking"
OPENAI_FIELD = "raw_data.choices[0].message.reasoning_content"
ANALYSIS_FIELD = "content.gpt_oss_analysis_channel"
ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?=<\|end\|>|<\|start\|>|<\|channel\|>|\Z)",
    re.DOTALL,
)

_local = threading.local()


def install_response_capture() -> bool:
    """Wrap ``OllamaChatConfig.transform_response`` once. Returns True if installed now."""
    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    original = OllamaChatConfig.transform_response
    if getattr(original, MARKER, False):
        return False

    @functools.wraps(original)
    def transform_response(self, model, raw_response, model_response, logging_obj,
                           request_data, *args, **kwargs):
        sink = getattr(_local, "sink", None)
        if sink is not None:
            try:
                body = raw_response.json()
            except ValueError:
                body = {"_unparsed_text": raw_response.text}
            sink.append({"response": body, "request_think": copy.deepcopy(
                request_data.get("think", None)) if "think" in request_data else "not_sent"})
        return original(self, model, raw_response, model_response, logging_obj,
                        request_data, *args, **kwargs)

    setattr(transform_response, MARKER, True)
    OllamaChatConfig.transform_response = transform_response
    return True


class _Sink:
    def __enter__(self) -> list:
        self.previous = getattr(_local, "sink", None)
        _local.sink = []
        return _local.sink

    def __exit__(self, *exc) -> None:
        _local.sink = self.previous


def raw_capture() -> _Sink:
    """Context manager: collects raw Ollama responses produced in this thread."""
    return _Sink()


def _item(field: str, value: Any) -> dict[str, Any]:
    if value is None:
        return {"field": field, "status": "absent", "text": None}
    return {"field": field, "status": "present" if value != "" else "empty", "text": value}


def extract_reasoning(raw_ollama: dict | None, raw_data: dict | None,
                      content: str | None) -> list[dict[str, Any]]:
    """Reasoning items for one agent message, one per source field that was available."""
    items: list[dict[str, Any]] = []
    if raw_ollama is not None:
        message = raw_ollama.get("message") or {}
        items.append(_item(OLLAMA_FIELD, message.get("thinking")))
    if raw_data is not None:
        choices = raw_data.get("choices") or [{}]
        message = (choices[0] or {}).get("message") or {}
        items.append(_item(OPENAI_FIELD, message.get("reasoning_content")))
    if content:
        segments = ANALYSIS_RE.findall(content)
        if segments:
            items.append({"field": ANALYSIS_FIELD, "status": "present",
                          "text": segments if len(segments) > 1 else segments[0]})
    if not items:
        items.append({"field": None, "status": "absent", "text": None})
    return items


def overall_status(items: list[dict[str, Any]]) -> str:
    statuses = {i["status"] for i in items}
    if "present" in statuses:
        return "present"
    return "empty" if "empty" in statuses else "absent"


class ReasoningCapture:
    """Per-episode capture around the agent's ``generate_next_message``."""

    def __init__(self, switch_name: str, switch_value: Any):
        self.switch = {"name": switch_name, "value": switch_value}
        self.turns: list[dict[str, Any]] = []

    def attach(self, orch) -> ReasoningCapture:
        try:
            install_response_capture()
        except ImportError:  # no LiteLLM: raw_data is still read
            pass
        agent = orch.agent
        original = agent.generate_next_message

        def generate_next_message(message, state):
            with raw_capture() as sink:
                out_msg, out_state = original(message, state)
            self.turns.append({"message": out_msg, "raw": list(sink)})
            return out_msg, out_state

        agent.generate_next_message = generate_next_message
        return self

    def finalize(self, messages: list) -> list[dict[str, Any]]:
        """One record per agent turn, with its message index in ``messages``."""
        index = {id(m): i for i, m in enumerate(messages)}
        by_stamp = {(m.role, m.timestamp): i for i, m in enumerate(messages)}
        records = []
        for turn_index, turn in enumerate(self.turns):
            msg = turn["message"]
            msg_index = index.get(id(msg), by_stamp.get((msg.role, msg.timestamp)))
            raws = turn["raw"]
            raw_ollama = raws[-1]["response"] if raws else None
            items = extract_reasoning(raw_ollama, msg.raw_data, msg.content)
            for item in items:
                item.update(turn_index=turn_index, message_index=msg_index)
            records.append(
                {
                    "turn_index": turn_index,
                    "message_index": msg_index,
                    "switch_configured": self.switch,
                    "switch_sent": [r["request_think"] for r in raws],
                    "requests": len(raws),
                    "status": overall_status(items),
                    "items": items,
                    "done_reason": raw_ollama.get("done_reason") if raw_ollama else None,
                    "prompt_eval_count": raw_ollama.get("prompt_eval_count") if raw_ollama
                    else None,
                    "eval_count": raw_ollama.get("eval_count") if raw_ollama else None,
                    "raw_ollama_responses": [r["response"] for r in raws],
                }
            )
        return records
