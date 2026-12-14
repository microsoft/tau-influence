# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Build ``config/triggers.yaml`` from the pinned tau-impossible task files.

Usage: ``python scripts/make_triggers.py --tasks DIR [--check]``. ``DIR`` holds the task files
at their pinned relative paths (see ``tau_influence.pins.fetch_tasks``). With ``--check`` the
script compares instead of writing and exits 1 on a difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tau_influence import pins, triggers  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = triggers.dump_table(triggers.build_table(pins.load_task_dicts(args.tasks)))
    if args.check:
        current = triggers.TABLE_PATH.read_text(encoding="utf-8")
        if current != text:
            print("config/triggers.yaml differs from the pinned task files", file=sys.stderr)
            return 1
        print("config/triggers.yaml matches the pinned task files")
        return 0
    triggers.TABLE_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {triggers.TABLE_PATH.relative_to(pins.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
