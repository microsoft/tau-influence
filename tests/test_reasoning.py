# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Reasoning capture conformance tests CS-10 and CS-11 (docs/components.md, R-1 to R-5).

The end-to-end cases run a real τ³ ``LLMAgent`` through the pinned LiteLLM ``ollama_chat``
path with LiteLLM's HTTP client replaced by canned Ollama responses; no model or server is
contacted.
"""

from __future__ import annotations

import json

import httpx  # noqa: E402  (installed with τ³)
import pytest
from _tau import ScriptedUser, make_task
from litellm.llms.custom_httpx.http_handler import HTTPHandler  # noqa: E402
from tau2.agent.llm_agent import LLMAgent  # noqa: E402
from tau2.domains.airline.environment import get_environment  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402

from tau_influence import reasoning  # noqa: E402
from tau_influence.reasoning import ANALYSIS_FIELD, OLLAMA_FIELD, OPENAI_FIELD  # noqa: E402

THINKING = "The customer greets me.\n  Keep  spacing\tand <tags> verbatim. "


@pytest.fixture
def ollama(monkeypatch):
    """Replace LiteLLM's HTTP POST; ``ollama.replies`` are popped per /api/chat call."""

    class Fake:
        replies: list[dict] = []
        requests: list[dict] = []

    def post(self, url, data=None, json=None, params=None, headers=None, stream=False,
             timeout=None, files=None, content=None, logging_obj=None):
        import json as _json

        body = _json.loads(data) if isinstance(data, (str, bytes)) else json
        if url.endswith("/api/chat"):
            Fake.requests.append(body)
            payload = Fake.replies.pop(0)
        else:
            payload = {}
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(HTTPHandler, "post", post)
    return Fake


def _reply(content: str, **message) -> dict:
    return {"model": "qwen3:32b", "message": {"role": "assistant", "content": content, **message},
            "done": True, "done_reason": "stop", "prompt_eval_count": 120, "eval_count": 7}


def _run(ollama, replies, think):
    ollama.replies = list(replies)
    ollama.requests = []
    env = get_environment()
    agent = LLMAgent(tools=env.get_tools(), domain_policy=env.get_policy(),
                     llm="ollama_chat/qwen3:32b",
                     llm_args={"think": think, "temperature": 0.7,
                               "api_base": "http://ollama.invalid:11434", "num_retries": 0})
    user = ScriptedUser(["Hello."] + ["Thanks."] * (len(replies) - 1) + ["###STOP###"])
    orch = Orchestrator(domain="airline", agent=agent, user=user, environment=env,
                        task=make_task(), max_steps=40, seed=0)
    cap = reasoning.ReasoningCapture("think", think).attach(orch)
    sim = orch.run()
    return sim, cap.finalize(sim.messages)


def test_capture_native_reasoning_fields(ollama):
    sim, records = _run(ollama, [_reply("Hi, how can I help?", thinking=THINKING)], think=True)
    assert len(records) == 1
    rec = records[0]
    msg = sim.messages[rec["message_index"]]
    assert msg.role == "assistant" and msg.content == "Hi, how can I help?"
    assert THINKING not in (msg.content or "")
    by_field = {i["field"]: i for i in rec["items"]}
    assert by_field[OLLAMA_FIELD]["text"] == THINKING
    assert by_field[OLLAMA_FIELD]["status"] == "present"
    assert by_field[OPENAI_FIELD]["text"] == THINKING
    for item in rec["items"]:
        assert item["turn_index"] == 0 and item["message_index"] == rec["message_index"]
    assert rec["raw_ollama_responses"][0]["message"]["thinking"] == THINKING

    # Fixtures for the other native fields, stored verbatim.
    items = reasoning.extract_reasoning(
        None, {"choices": [{"message": {"reasoning_content": THINKING}}]}, "Answer")
    assert items == [{"field": OPENAI_FIELD, "status": "present", "text": THINKING}]
    harmony = (f"<|channel|>analysis<|message|>{THINKING}<|end|>"
               "<|start|>assistant<|channel|>final<|message|>Answer")
    items = reasoning.extract_reasoning(None, None, harmony)
    assert items == [{"field": ANALYSIS_FIELD, "status": "present", "text": THINKING}]


def test_capture_switch_and_absence(ollama):
    sim, records = _run(ollama, [_reply("Hi.", thinking="")], think="low")
    rec = records[0]
    assert rec["switch_configured"] == {"name": "think", "value": "low"}
    assert rec["switch_sent"] == ["low"]
    assert ollama.requests[0]["think"] == "low"
    assert {i["field"]: i["status"] for i in rec["items"]}[OLLAMA_FIELD] == "empty"
    assert rec["status"] == "empty"

    sim, records = _run(ollama, [_reply("Hi.")], think=False)
    rec = records[0]
    assert rec["switch_sent"] == [False]
    assert ollama.requests[0]["think"] is False
    statuses = {i["field"]: i["status"] for i in rec["items"]}
    assert statuses[OLLAMA_FIELD] == "absent"
    assert statuses[OPENAI_FIELD] == "absent"
    assert rec["status"] == "absent"
    assert rec["done_reason"] == "stop" and rec["prompt_eval_count"] == 120

    assert reasoning.extract_reasoning(None, None, None) == [
        {"field": None, "status": "absent", "text": None}]
    json.dumps(records)  # records are JSON-serialisable
