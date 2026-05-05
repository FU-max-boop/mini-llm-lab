#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python3 experiments/family_b_context_visibility_ladder_probe.py
python3 experiments/family_b_head_visibility_grid_probe.py
python3 experiments/family_b_depth_visibility_grid_probe.py
python3 experiments/family_b_single_clue_shortcut_diagnostic.py
python3 experiments/family_b_context_visibility_ladder_probe.py --scale stage1
python3 experiments/family_b_head_visibility_grid_probe.py --scale stage1
python3 experiments/family_b_depth_visibility_grid_probe.py --scale stage1
python3 experiments/family_b_single_clue_shortcut_diagnostic.py --scale stage1
python3 experiments/family_b_bridge_visibility_probe.py
python3 experiments/family_b_bridge_shortcut_probe.py
python3 experiments/family_b_main_figure.py
python3 scripts/audit_public_claims.py
