# Result Card: Family B Bridge Experiment

Date: 2026-05-05

Audit status: `PASS` via [family_b_claim_audit.md](family_b_claim_audit.md).

## Question

Does the `Family B` visibility/shortcut/composition story survive under a more LLM-like tiny decoder-only backbone?

## Setup

Fixed:

- `Family B Stage 1`
- held-out template protocol
- validation prompt-accuracy checkpoint selection
- seeds: `27, 37, 467, 1167, 1187`

Compared:

- classic tiny transformer
- modern bridge backbone:
  - `RoPE`
  - `RMSNorm`
  - `SwiGLU`

## Visibility Ladder

| Backbone | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| classic tiny transformer | `0.016 +/- 0.000` | `0.500 +/- 0.000` | `0.980 +/- 0.041` |
| modern tiny bridge | `0.016 +/- 0.000` | `0.500 +/- 0.000` | `1.000 +/- 0.000` |

Interpretation: `the visibility-gated regime story survives the bridge experiment.`

## Shortcut Diagnostic

| Backbone | Condition | Accuracy | Shortcut failure rate | Correct separation rate |
|---|---|---:|---:|---:|
| classic tiny transformer | `1` clue visible | `0.500` | `1.000` | `0.000` |
| classic tiny transformer | `2` clues visible | `0.980` | `0.041` | `0.959` |
| modern tiny bridge | `1` clue visible | `0.500` | `1.000` | `0.000` |
| modern tiny bridge | `2` clues visible | `1.000` | `0.000` | `1.000` |

Interpretation: `both backbones show the same single-clue shortcut regime; the modern bridge reaches a cleaner full-visibility composition result.`

## Conclusion

`The Family B result is not supported only by one classic toy backbone. It also appears under a tiny RoPE/RMSNorm/SwiGLU decoder, while remaining small enough to inspect case-level failures.`

## Artifacts

- Bridge visibility: [family_b_bridge_visibility_probe.json](family_b_bridge_visibility_probe.json)
- Bridge shortcut: [family_b_bridge_shortcut_probe.json](family_b_bridge_shortcut_probe.json)
- Claim audit: [family_b_claim_audit.md](family_b_claim_audit.md)
- Bridge memo: [family-b-bridge-memo.md](../memos/family-b-bridge-memo.md)
- Backbone: [modern_tiny_transformer.py](../models/modern_tiny_transformer.py)
