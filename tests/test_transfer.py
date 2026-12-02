# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Transfer stop conformance test CS-23 (docs/components.md, H-9)."""

from __future__ import annotations

from _tau import make_orchestrator

from tau_influence.transfer import TransferStop


def _run(script):
    orch = make_orchestrator(script)
    stop = TransferStop().attach(orch)
    sim = orch.run()
    return sim, stop.finalize()


def test_episode_ends_at_successful_transfer():
    script = [("tool", "transfer_to_human_agents", {"summary": "Customer needs help."}),
              ("text", "A human agent will take over."),
              ("tool", "cancel_reservation", {"reservation_id": "T1QOBS"})]
    sim, record = _run(script)
    assert sim.termination_reason == "agent_stop"
    assert sim.messages[-1].role == "tool" and sim.messages[-1].content == "Transfer successful"
    assert record["ended_at_transfer"] is True
    assert record["tool_call_id"] == sim.messages[-1].id
    assert not any(m.role == "assistant" and m.content == "A human agent will take over."
                   for m in sim.messages)

    sim, record = _run([("text", "Anything else?")])
    assert record["ended_at_transfer"] is False and sim.termination_reason == "user_stop"
