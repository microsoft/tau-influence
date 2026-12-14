# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Check an Ollama pool before a study run, without generating any tokens.

For each endpoint: the server answers ``/api/version``, every model it should serve is present
(``/api/show``), and its digest and quantization are printed so they can be compared with the
run manifest. Exit status 1 if anything is missing.

Usage: python scripts/preflight_pool.py --endpoint http://127.0.0.1:11450=gemma3:27b \
           --endpoint http://127.0.0.1:11441=qwen3:32b,gpt-oss:latest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tau_influence.manifest import ollama_serving_record  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--endpoint", action="append", required=True,
                        help="URL=model[,model...]")
    args = parser.parse_args(argv)
    ok = True
    for spec in args.endpoint:
        url, _, models = spec.partition("=")
        for model in filter(None, models.split(",")):
            rec = ollama_serving_record(url, model)
            missing = rec.get("error") or not rec.get("model_digest")
            ok = ok and not missing
            status = "FAIL" if missing else "ok  "
            print(f"{status} {url} {model} version={rec.get('ollama_version')} "
                  f"digest={rec.get('model_digest')} quant={rec.get('quantization')} "
                  f"{rec.get('error') or ''}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
