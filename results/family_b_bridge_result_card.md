# Result Card: Family B Bridge Experiment

Date: 2026-04-20

## Question

Does the current `Family B` visibility/shortcut/composition story survive under a more LLM-like tiny decoder-only backbone?

## Setup

Fixed:

- `Family B Stage 1`
- held-out template protocol
- prompt-aligned checkpoint selection
- seeds: `27, 37, 467, 1167, 1187`

Compared:

- classic tiny backbone
- modern bridge backbone:
  - `RoPE`
  - `RMSNorm`
  - `SwiGLU`

## Visibility Ladder

### Classic

- `0 clues visible`: `0.016`
- `1 clue visible`: `0.481`
- `2 clues visible`: `0.877`

### Modern Bridge

- `0 clues visible`: `0.016`
- `1 clue visible`: `0.500`
- `2 clues visible`: `1.000`

Interpretation: `The visibility-gated regime story survives the bridge experiment and becomes cleaner there.`

## Shortcut Diagnostic

### Classic

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.247`
  - `correct_separation_rate = 0.753`

### Modern Bridge

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.000`
  - `correct_separation_rate = 1.000`

Interpretation: `The single-clue shortcut regime and its breakdown at full visibility survive the bridge experiment as well.`

## Conclusion

`The Family B visibility/shortcut result also appears under a more LLM-like tiny decoder-only transformer, where the shortcut/composition transition becomes cleaner.`

## Artifacts

- Bridge visibility: [family_b_bridge_visibility_probe.json](family_b_bridge_visibility_probe.json)
- Bridge shortcut: [family_b_bridge_shortcut_probe.json](family_b_bridge_shortcut_probe.json)
- Bridge memo: [family-b-bridge-memo.md](../memos/family-b-bridge-memo.md)
- Backbone: [modern_tiny_transformer.py](../models/modern_tiny_transformer.py)
