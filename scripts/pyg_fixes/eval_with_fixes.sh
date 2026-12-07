#!/bin/bash
# Test AP of trained models with the two bugs of PyG 2.8.1's TGN code fixed (README.md in this folder):
#   bash scripts/pyg_fixes/eval_with_fixes.sh tgn_wikipedia_s0 tgn_mooc_s1 ...
# Applies both patches to a temporary copy of the installed torch_geometric (the installed package is left as it is),
# then runs scripts/eval_test_ap.py with that copy for both memory protocols. Results: results/test_ap_pygfixed[_carried]/.
set -eu
FIXES=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$FIXES/../.." && pwd)
PY=${PY:-$HOME/.cache/lategraph/venv/bin/python}
INSTALLED=$("$PY" -c "import os, torch_geometric; print(os.path.dirname(torch_geometric.__file__))" 2>/dev/null)
FIXED=$(mktemp -d "${TMPDIR:-/tmp}/pyg_fixed.XXXXXX")
trap 'rm -rf "$FIXED"' EXIT
cp -R "$INSTALLED" "$FIXED/torch_geometric"
for fix in last_neighbor_loader scatter_argmax_fallback; do
  patch -s -p1 -d "$FIXED" < "$FIXES/$fix.patch"
done
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$FIXED"
"$PY" scripts/eval_test_ap.py --models "$@" --outdir test_ap_pygfixed
"$PY" scripts/eval_test_ap.py --models "$@" --carried --outdir test_ap_pygfixed_carried
