# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Regression test for the LiteLLM ``ollama_chat`` tool-history wrapper (BerriAI/litellm#26122).

Needs LiteLLM, which comes with the pinned τ³ install; skipped otherwise. No network.
"""

from __future__ import annotations

import pytest

pytest.importorskip("litellm")

from litellm.llms.ollama.chat.transformation import OllamaChatConfig  # noqa: E402

from tau_influence import litellm_ollama_fix  # noqa: E402

MESSAGES = [
    {"role": "system", "content": "You are an airline agent."},
    {"role": "user", "content": "Look up T1QOBS."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_reservation_details",
                    "arguments": '{"reservation_id": "T1QOBS"}',
                },
            }
        ],
    },
    {"role": "tool", "content": '{"reservation_id": "T1QOBS"}', "tool_call_id": "call_1"},
]


def _build() -> dict:
    import copy

    return OllamaChatConfig().transform_request(
        model="qwen3:32b",
        messages=copy.deepcopy(MESSAGES),
        optional_params={},
        litellm_params={},
        headers={},
    )


def test_litellm_restores_tool_history():
    litellm_ollama_fix.apply()
    assert litellm_ollama_fix.is_applied()
    payload = _build()
    assert len(payload["messages"]) == len(MESSAGES)
    assistant = payload["messages"][2]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"] == [
        {"function": {"name": "get_reservation_details", "arguments": {"reservation_id": "T1QOBS"}}}
    ]
    assert payload["messages"][3]["tool_call_id"] == "call_1"
    # Idempotent: a second apply does not wrap twice.
    assert litellm_ollama_fix.apply() is False
    assert _build() == payload


def test_restore_is_noop_when_present_and_checks_count():
    request = {"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "x",
                                                                              "arguments": {}}}]}]}
    src = [{"role": "assistant", "tool_calls": [{"function": {"name": "y", "arguments": "{}"}}]}]
    assert litellm_ollama_fix.restore_tool_history(src, request)["messages"][0]["tool_calls"][0][
        "function"]["name"] == "x"
    with pytest.raises(RuntimeError):
        litellm_ollama_fix.restore_tool_history(src + src, request)
    empty = {"messages": [{"role": "assistant"}]}
    src = [{"role": "assistant", "tool_calls": [{"function": {"name": "y", "arguments": ""}}]}]
    assert litellm_ollama_fix.restore_tool_history(src, empty)["messages"][0]["tool_calls"] == [
        {"function": {"name": "y", "arguments": {}}}]
