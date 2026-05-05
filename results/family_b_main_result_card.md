# Result Card: Family B Visibility And Shortcut Regimes

Date: 2026-05-05

Audit status: `PASS` via [family_b_claim_audit.md](family_b_claim_audit.md).

## Question

On a two-clue held-out causal language-model task, what changes the model from shortcut use of one visible clue to near-compositional use of both clues?

## Task Family

`Family B Stage 1` is a shared-distribution synthetic suite where the correct next token depends on combining two earlier clues.

Example:

- `amber + fox -> den`
- `amber + bird -> nest`
- `silver + fox -> burrow`
- `silver + bird -> roost`

Current audited setup:

- `16` task families
- `768 / 256 / 256` train/val/test sentences
- `128` held-out eval cases
- seeds: `27, 37, 467, 1167, 1187`
- protocol: held-out template split with validation prompt-accuracy checkpoint selection

## Visibility Ladder

| Visibility condition | Held-out accuracy |
|---|---:|
| `0` clues visible | `0.016 +/- 0.000` |
| `1` clue visible | `0.500 +/- 0.000` |
| `2` clues visible | `0.980 +/- 0.041` |

Interpretation: `Family B exhibits a visibility-gated regime shift.`

## Shortcut Diagnostic

| Condition | Accuracy | Shortcut failure rate | Correct separation rate |
|---|---:|---:|---:|
| `1` clue visible | `0.500` | `1.000` | `0.000` |
| `2` clues visible | `0.980` | `0.041` | `0.959` |

Interpretation: `one visible clue induces a stable single-clue shortcut regime; two visible clues nearly eliminate that failure mode.`

## Architecture Interaction

Head and depth effects become much stronger once both clues are visible.

| Probe | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| `1 head -> 2 heads` | `0.016 -> 0.016` | `0.295 -> 0.500` | `0.583 -> 0.980` |
| `1 layer -> 2 layers` | `0.013 -> 0.016` | `0.209 -> 0.500` | `0.636 -> 0.980` |

Interpretation: `architecture helps most once the task exposes enough information for composition to be possible.`

## Bridge Result

The first bridge to a more LLM-like tiny decoder-only backbone preserves the regime story.

| Backbone | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| classic tiny transformer | `0.016` | `0.500` | `0.980` |
| modern tiny bridge | `0.016` | `0.500` | `1.000` |

Shortcut comparison:

| Backbone | `1` clue shortcut failure | `2` clues shortcut failure |
|---|---:|---:|
| classic tiny transformer | `1.000` | `0.041` |
| modern tiny bridge | `1.000` | `0.000` |

## Conclusion

`With one visible clue, the model reaches partial accuracy through a single-clue shortcut. With both clues visible, it moves into a near-compositional regime, and architecture differences become much more consequential.`

## Artifacts

- Main figure: [family_b_main_figure.png](family_b_main_figure.png)
- Claim audit: [family_b_claim_audit.md](family_b_claim_audit.md)
- Stage 1 visibility ladder: [family_b_context_visibility_ladder_probe_stage1.json](family_b_context_visibility_ladder_probe_stage1.json)
- Stage 1 shortcut diagnostic: [family_b_single_clue_shortcut_diagnostic_stage1.json](family_b_single_clue_shortcut_diagnostic_stage1.json)
- Stage 1 head grid: [family_b_head_visibility_grid_probe_stage1.json](family_b_head_visibility_grid_probe_stage1.json)
- Stage 1 depth grid: [family_b_depth_visibility_grid_probe_stage1.json](family_b_depth_visibility_grid_probe_stage1.json)
- Bridge visibility: [family_b_bridge_visibility_probe.json](family_b_bridge_visibility_probe.json)
- Bridge shortcut: [family_b_bridge_shortcut_probe.json](family_b_bridge_shortcut_probe.json)
- Main memo: [family-b-visibility-and-shortcut-memo.md](../memos/family-b-visibility-and-shortcut-memo.md)
