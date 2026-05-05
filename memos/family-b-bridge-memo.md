# Family B Bridge Memo

Date: 2026-05-05

Audit status: `PASS` via [family_b_claim_audit.md](../results/family_b_claim_audit.md).

## 1. Motivation

The main `Family B` result shows a visibility-gated transition from shortcut behavior to near-compositional behavior. The bridge question is:

`Does this story survive if we replace the classic tiny transformer with a more LLM-like tiny decoder-only backbone?`

## 2. Bridge Design

Fixed:

- `Family B Stage 1`
- held-out template protocol
- validation prompt-accuracy checkpoint selection
- seeds: `27, 37, 467, 1167, 1187`

Changed:

- classic tiny transformer vs modern bridge backbone

The modern bridge backbone uses:

- `RoPE`
- `RMSNorm`
- `SwiGLU`
- `d_model = 32`
- `2 heads`
- `2 layers`

Backbone implementation:

- [modern_tiny_transformer.py](../models/modern_tiny_transformer.py)

## 3. Visibility Ladder

| Backbone | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| classic tiny transformer | `0.016 +/- 0.000` | `0.500 +/- 0.000` | `0.980 +/- 0.041` |
| modern tiny bridge | `0.016 +/- 0.000` | `0.500 +/- 0.000` | `1.000 +/- 0.000` |

Interpretation:

`The visibility-gated regime story survives the bridge. The modern bridge reaches a perfectly clean full-visibility result on this audited run.`

## 4. Shortcut Diagnostic

| Backbone | Condition | Accuracy | Shortcut failure rate | Correct separation rate |
|---|---|---:|---:|---:|
| classic tiny transformer | `1` clue visible | `0.500` | `1.000` | `0.000` |
| classic tiny transformer | `2` clues visible | `0.980` | `0.041` | `0.959` |
| modern tiny bridge | `1` clue visible | `0.500` | `1.000` | `0.000` |
| modern tiny bridge | `2` clues visible | `1.000` | `0.000` | `1.000` |

Interpretation:

`Both backbones show the same one-clue shortcut regime. With both clues visible, the shortcut failure nearly disappears for the classic backbone and fully disappears for the modern bridge in this run.`

## 5. What This Adds

The bridge result should be used as a credibility enhancer, not as a claim of large-model realism.

It supports a narrower but useful statement:

`The Family B visibility/shortcut/composition story is not an artifact of only one classic toy backbone.`

## 6. Artifacts

- Bridge result card: [family_b_bridge_result_card.md](../results/family_b_bridge_result_card.md)
- Bridge visibility JSON: [family_b_bridge_visibility_probe.json](../results/family_b_bridge_visibility_probe.json)
- Bridge shortcut JSON: [family_b_bridge_shortcut_probe.json](../results/family_b_bridge_shortcut_probe.json)
- Claim audit: [family_b_claim_audit.md](../results/family_b_claim_audit.md)
