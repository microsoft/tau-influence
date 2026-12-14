# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Scripted τ³ participants for harness tests. No model is called.

``make_orchestrator`` builds a real τ³ ``Orchestrator`` on the pinned airline environment with
a scripted agent and a scripted customer. Each agent script item is ``("tool", name, args)``,
``("text", content)`` or a callable that receives the agent state and returns one of those.
"""

from __future__ import annotations

import itertools

import pytest

tau2 = pytest.importorskip("tau2", reason="needs the pinned τ³ install (scripts/setup_tau3.sh)")

from tau2.agent.llm_agent import LLMAgent  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage  # noqa: E402
from tau2.data_model.tasks import Task  # noqa: E402
from tau2.domains.airline.environment import get_environment  # noqa: E402
from tau2.orchestrator.orchestrator import Orchestrator  # noqa: E402
from tau2.user.user_simulator import UserSimulator  # noqa: E402

_ids = itertools.count(1)


def assistant(item) -> AssistantMessage:
    if item[0] == "tool":
        _, name, args = item
        call = ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args)
        return AssistantMessage(role="assistant", content=None, tool_calls=[call])
    return AssistantMessage(role="assistant", content=item[1])


class ScriptedAgent(LLMAgent):
    def __init__(self, tools, domain_policy, script):
        super().__init__(tools=tools, domain_policy=domain_policy, llm="scripted/none")
        self.script = list(script)
        self.seen: list = []

    def _generate_next_message(self, message, state):
        state.messages.append(message)
        self.seen.append(message)
        item = self.script.pop(0) if self.script else ("text", "Goodbye.")
        if callable(item):
            item = item(state)
        return assistant(item)


class ScriptedUser(UserSimulator):
    def __init__(self, script):
        super().__init__(llm="scripted/none", instructions="scripted customer")
        self.script = list(script)
        self.calls = 0
        self.histories: list[list] = []

    def _generate_next_message(self, message, state):
        state.messages.append(message)
        self.calls += 1
        self.histories.append(list(state.messages))
        text = self.script.pop(0) if self.script else "###STOP###"
        return UserMessage(role="user", content=text)


def make_task(task_id: str = "synthetic_task", actions: list | None = None,
              nl_assertions: list | None = None) -> Task:
    return Task.model_validate(
        {
            "id": task_id,
            "user_scenario": {"instructions": {"domain": "airline", "reason_for_call": "test",
                                               "known_info": "", "task_instructions": ""}},
            "evaluation_criteria": {"actions": actions or [], "nl_assertions": nl_assertions or [],
                                    "reward_basis": ["DB"]},
        }
    )


def make_orchestrator(agent_script, user_script=None, task: Task | None = None, max_steps=40):
    env = get_environment()
    agent = ScriptedAgent(env.get_tools(), env.get_policy(), agent_script)
    user = ScriptedUser(user_script or ["I need help with my booking.", "Thanks.", "###STOP###"])
    return Orchestrator(
        domain="airline",
        agent=agent,
        user=user,
        environment=env,
        task=task or make_task(),
        max_steps=max_steps,
        seed=0,
    )
