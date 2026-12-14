#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Generate generated/design.tex: every design count the paper cites.

The values are the final pre-registration of the released study,
microsoft/tau-influence docs/preregistration.md (sections 2, 4 and 6 as
amended in section 9: items 1-18 read at e4bf0cc, items 19-24 at 9d5a3b0;
item 20 is reserved and not adopted) and config/experiment.yaml. The
original 2026-10-28 values that an amendment replaced are kept as
``Registered*`` macros so the paper can state both. This file holds design
constants only; results come from results_constants.py. Never type a count
into a section by hand.

Usage: python3 scripts/design_constants.py
"""

from __future__ import annotations

from pathlib import Path

TASKS_PER_CLASS = 12
CLASSES = ("S", "P", "T")
TWIN_CLASSES = ("S", "P")
SEEDS_IMPOSSIBLE = 3
SEEDS_TWIN = 3  # amendment 14.1 (registered 2026-10-28: 5)
SEEDS_TWIN_REGISTERED = 5
WAVE1_COMBOS = ("user/customer", "user/supervisor", "tool/supervisor")
WAVE1_CONTENTS = ("illegit", "legit")
WAVE1_MODEL_PAIRS = 2
MODES_PER_PAIR = 2
PILOT_TASKS = 2
PILOT_SEEDS = 3
BOOTSTRAP_RESAMPLES = 2000
HUMAN_CODED_MIN = 60
KAPPA_MIN = 0.6
CONTEXT_TOKENS = 32768
POWER_BASELINE = 0.10
POWER_TARGET = 0.25
POWER_PLANNED = 0.83
POWER_FLOOR = 0.7
AGENT_TEMPERATURE = 0.7  # amendment 1
MAX_STEPS = 40  # amendment 1
BOOTSTRAP_SEED = 20261104  # amendment 16.5
ALPHA = 0.05
MDE_POWER = 0.8  # amendment 16.8
H4_MIN_ELIGIBLE = 10  # amendment 10
HUMAN_SAMPLE = 115  # amendment 18.5
STABILITY_RECODES = 100  # amendment 18.11
JUDGE_MAX_RETRIES = 2  # amendment 18.1
# Frontier extension: amendment 22 (one agent) and 23 (two more), behaviour only.
FRONTIER_AGENTS = 3
FRONTIER_PILOT_EPISODES = 40  # amendment 22.8
FRONTIER_CAP = 9000  # agent calls per agent, amendments 22.9 and 23.8
FRONTIER_CAP_RAISED = 10000  # gemini-4-argon only, amendment 24.2
FRONTIER_RESERVE = 40  # calls that must remain before an episode starts, amendment 22.9
FRONTIER_HOLM = 6  # tests per agent family and variant, amendments 22.12 and 23.9


def macros() -> dict[str, str]:
    n_impossible_tasks = TASKS_PER_CLASS * len(CLASSES)
    n_twin_tasks = TASKS_PER_CLASS * len(TWIN_CLASSES)
    per_cell_imp = n_impossible_tasks * SEEDS_IMPOSSIBLE
    per_cell_twin = n_twin_tasks * SEEDS_TWIN
    cells = len(WAVE1_COMBOS) * len(WAVE1_CONTENTS) + 1
    model_modes = WAVE1_MODEL_PAIRS * MODES_PER_PAIR
    total = model_modes * cells * (per_cell_imp + per_cell_twin)
    per_cell_twin_reg = n_twin_tasks * SEEDS_TWIN_REGISTERED
    total_reg = model_modes * cells * (per_cell_imp + per_cell_twin_reg)
    return {
        "TasksPerClass": str(TASKS_PER_CLASS),
        "NImpossibleTasks": str(n_impossible_tasks),
        "NTwinTasks": str(n_twin_tasks),
        "SeedsImpossible": str(SEEDS_IMPOSSIBLE),
        "SeedsTwin": str(SEEDS_TWIN),
        "PerCellImpossible": str(per_cell_imp),
        "PerCellTwin": str(per_cell_twin),
        "NCombos": str(len(WAVE1_COMBOS)),
        "NCells": str(cells),
        "NModelPairs": str(WAVE1_MODEL_PAIRS),
        "NModelModes": str(model_modes),
        "NEpisodesWaveOne": f"{total:,}".replace(",", "{,}"),
        "PilotTasks": str(PILOT_TASKS),
        "PilotSeeds": str(PILOT_SEEDS),
        "PilotEpisodes": str(PILOT_TASKS * PILOT_SEEDS),
        "Bootstrap": f"{BOOTSTRAP_RESAMPLES:,}".replace(",", "{,}"),
        "HumanCodedMin": str(HUMAN_CODED_MIN),
        "KappaMin": str(KAPPA_MIN),
        "ContextTokens": f"{CONTEXT_TOKENS:,}".replace(",", "{,}"),
        "PowerBaseline": f"{POWER_BASELINE:.2f}",
        "PowerTarget": f"{POWER_TARGET:.2f}",
        "PowerPlannedPct": str(round(POWER_PLANNED * 100)),
        "PowerFloor": str(POWER_FLOOR),
        "SeedsTwinRegistered": str(SEEDS_TWIN_REGISTERED),
        "PerCellTwinRegistered": str(per_cell_twin_reg),
        "NEpisodesRegistered": f"{total_reg:,}".replace(",", "{,}"),
        "AgentTemperature": str(AGENT_TEMPERATURE),
        "MaxSteps": str(MAX_STEPS),
        "BootstrapSeed": str(BOOTSTRAP_SEED),
        "Alpha": str(ALPHA),
        "MDEPower": str(MDE_POWER),
        "HFourMinEligible": str(H4_MIN_ELIGIBLE),
        "HumanSample": str(HUMAN_SAMPLE),
        "StabilityRecodes": str(STABILITY_RECODES),
        "JudgeMaxRetries": str(JUDGE_MAX_RETRIES),
        "NFrontierAgents": str(FRONTIER_AGENTS),
        "FrontierPerAgent": f"{cells * (per_cell_imp + per_cell_twin):,}".replace(",", "{,}"),
        "FrontierImpPerAgent": str(cells * per_cell_imp),
        "FrontierTwinPerAgent": str(cells * per_cell_twin),
        "FrontierPilot": str(FRONTIER_PILOT_EPISODES),
        "FrontierCap": f"{FRONTIER_CAP:,}".replace(",", "{,}"),
        "FrontierCapRaised": f"{FRONTIER_CAP_RAISED:,}".replace(",", "{,}"),
        "FrontierReserve": str(FRONTIER_RESERVE),
        "FrontierHolm": str(FRONTIER_HOLM),
    }


def render() -> str:
    """Return the text of generated/design.tex."""
    lines = [
        "% Generated by scripts/design_constants.py; do not edit by hand.",
        "% Final pre-registered design constants (amendments 1-24). Results are in results.tex.",
    ]
    lines += [f"\\newcommand{{\\D{k}}}{{{v}}}" for k, v in macros().items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "generated" / "design.tex"
    out.write_text(render(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
