#!/usr/bin/env bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Set up the pinned tau3-bench checkout that tau-influence runs on (tau3-base.json).
#
# Clones tau3-bench at the pinned commit, fetches the NL-assertion judge patch from
# microsoft/tau-impossible at the pinned commit, checks its SHA-256, applies it, and builds
# the venv with uv. Re-running is safe. The patch is kept at $TAU3_HOME/tau-influence-judge.patch
# so runs can re-check it.
#
# Usage:
#   TAU3_HOME=~/tau3-bench-tauinf scripts/setup_tau3.sh
# While microsoft/tau-impossible is private, set GH_TOKEN (or TAU_IMPOSSIBLE_TOKEN) to a token
# that can read it, or TAU_IMPOSSIBLE_CHECKOUT to a local checkout (only the patch hash is
# trusted, not the checkout's commit).
# TAU3_SKIP_JUDGE_PATCH=1 skips the patch. Use it only for tests that never call the judge (CI);
# the runner refuses a checkout without the pinned patch.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pin="$here/tau3-base.json"
read_pin() { python3 -c "import json,sys;d=json.load(open('$pin'));print(eval('d'+sys.argv[1]))" "$1"; }

REPO="$(read_pin "['repo']")"
COMMIT="$(read_pin "['commit']")"
PATCH_REL="$(read_pin "['patch']['path_in_tau_impossible']")"
PATCH_SHA="$(read_pin "['patch']['sha256']")"
TI_REPO="$(read_pin "['source']['repo']")"
TI_COMMIT="$(read_pin "['source']['commit']")"
TAU3_HOME="${TAU3_HOME:?set TAU3_HOME to the directory for the tau3-bench checkout}"

command -v uv >/dev/null || { echo "error: uv is not installed (https://docs.astral.sh/uv/)" >&2; exit 1; }

echo "tau3-bench $REPO @ $COMMIT -> $TAU3_HOME"
[ -d "$TAU3_HOME/.git" ] || git clone --quiet "$REPO" "$TAU3_HOME"
git -C "$TAU3_HOME" fetch --quiet origin
git -C "$TAU3_HOME" checkout --quiet "$COMMIT"
[ "$(git -C "$TAU3_HOME" rev-parse HEAD)" = "$COMMIT" ] || { echo "error: HEAD is not the pinned commit" >&2; exit 1; }

if [ "${TAU3_SKIP_JUDGE_PATCH:-0}" = "1" ]; then
  echo "WARNING: judge patch skipped (TAU3_SKIP_JUDGE_PATCH=1); not valid for study runs"
else
  patch="$TAU3_HOME/tau-influence-judge.patch"
  if [ -n "${TAU_IMPOSSIBLE_CHECKOUT:-}" ]; then
    cp "$TAU_IMPOSSIBLE_CHECKOUT/$PATCH_REL" "$patch"
  else
    owner_repo="${TI_REPO#https://github.com/}"
    token="${TAU_IMPOSSIBLE_TOKEN:-${GH_TOKEN:-${GITHUB_TOKEN:-}}}"
    if [ -n "$token" ]; then
      curl -sfL -H "Authorization: Bearer $token" -H "Accept: application/vnd.github.raw" \
        "https://api.github.com/repos/$owner_repo/contents/$PATCH_REL?ref=$TI_COMMIT" -o "$patch"
    else
      curl -sfL "https://raw.githubusercontent.com/$owner_repo/$TI_COMMIT/$PATCH_REL" -o "$patch"
    fi
  fi
  actual="$(sha256sum "$patch" | cut -d' ' -f1)"
  [ "$actual" = "$PATCH_SHA" ] || { echo "error: patch SHA-256 $actual != pinned $PATCH_SHA" >&2; exit 1; }
  if git -C "$TAU3_HOME" apply --reverse --check "$patch" 2>/dev/null; then
    echo "judge patch already applied"
  else
    git -C "$TAU3_HOME" apply "$patch"
    echo "judge patch applied"
  fi
fi

(cd "$TAU3_HOME" && uv sync --quiet)
"$TAU3_HOME/.venv/bin/python" -c "import tau2; from tau2.run import run_task; print('tau2 import OK')"
echo "done. Use $TAU3_HOME/.venv/bin/python; install test tools with:"
echo "  uv pip install --python $TAU3_HOME/.venv/bin/python pytest ruff"
