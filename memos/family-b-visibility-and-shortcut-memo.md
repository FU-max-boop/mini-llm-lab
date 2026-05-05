# Family B Visibility And Shortcut Memo

Date: 2026-05-05

Audit status: `PASS` via [family_b_claim_audit.md](../results/family_b_claim_audit.md).

## 1. Motivation

The project studies a small but useful question:

`When does a tiny causal transformer genuinely use earlier context, and when does it only exploit a partial shortcut?`

`Family B` isolates this question with a two-clue task. The target token is determined by a pair of earlier clues, not by either clue alone.

Example:

```text
amber + fox  -> den
amber + bird -> nest
silver + fox -> burrow
silver + bird -> roost
```

## 2. Protocol

The current audited line uses `Family B Stage 1`:

- `16` task families
- `768 / 256 / 256` train/val/test sentences
- `128` held-out eval cases
- seeds: `27, 37, 467, 1167, 1187`
- held-out template split
- validation prompt-accuracy checkpoint selection

The visibility ladder is:

- `seq_len = 2`: `0` clues visible
- `seq_len = 4`: `1` clue visible
- `seq_len = 5`: `2` clues visible

## 3. Main Result

| Visibility condition | Held-out accuracy |
|---|---:|
| `0` clues visible | `0.016 +/- 0.000` |
| `1` clue visible | `0.500 +/- 0.000` |
| `2` clues visible | `0.980 +/- 0.041` |

The important pattern is not merely that longer context helps. The model enters different behavioral regimes:

- with `0` clues, it is effectively guessing locally
- with `1` clue, it reaches partial accuracy through a stable shortcut
- with `2` clues, it moves into a near-compositional regime

## 4. Shortcut Diagnostic

The shortcut diagnostic checks whether the model collapses onto a single-clue-compatible answer.

| Condition | Accuracy | Shortcut failure rate | Correct separation rate |
|---|---:|---:|---:|
| `1` clue visible | `0.500` | `1.000` | `0.000` |
| `2` clues visible | `0.980` | `0.041` | `0.959` |

This makes the mechanism clearer:

`one visible clue creates a stable single-clue shortcut; both clues visible almost eliminate that shortcut failure.`

## 5. Architecture Interaction

The head/depth grids show that architecture changes are most valuable when the composition problem is actually visible.

| Probe | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| `1 head -> 2 heads` | `0.016 -> 0.016` | `0.295 -> 0.500` | `0.583 -> 0.980` |
| `1 layer -> 2 layers` | `0.013 -> 0.016` | `0.209 -> 0.500` | `0.636 -> 0.980` |

Interpretation:

`architecture helps most once the task exposes enough information for composition to be possible.`

## 6. Bridge To A More LLM-Like Tiny Backbone

The bridge experiment keeps the same task and protocol but swaps the classic toy backbone for a tiny decoder with:

- `RoPE`
- `RMSNorm`
- `SwiGLU`

| Backbone | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| classic tiny transformer | `0.016` | `0.500` | `0.980` |
| modern tiny bridge | `0.016` | `0.500` | `1.000` |

Shortcut comparison:

| Backbone | `1` clue shortcut failure | `2` clues shortcut failure |
|---|---:|---:|
| classic tiny transformer | `1.000` | `0.041` |
| modern tiny bridge | `1.000` | `0.000` |

This does not claim large-model realism. It does show that the result is not tied only to one classic toy backbone.

## 7. Current Claim

`Tiny causal transformers enter different context-use regimes depending on clue visibility. In Family B, one visible clue induces a stable shortcut regime, while jointly visible clues enable near-compositional use of context. Architecture effects become much stronger once the model is in the higher-visibility regime.`

## 8. Why This Is Useful

This gives the project a sharper research identity than a generic "more context is better" observation:

- it separates partial-evidence shortcut use from full-evidence composition
- it measures failure modes, not just accuracy
- it checks whether architecture effects depend on information visibility
- it includes a first bridge to a more LLM-like tiny backbone

## 9. Artifacts

- Result card: [family_b_main_result_card.md](../results/family_b_main_result_card.md)
- Main figure: [family_b_main_figure.png](../results/family_b_main_figure.png)
- Claim audit: [family_b_claim_audit.md](../results/family_b_claim_audit.md)
- Visibility ladder JSON: [family_b_context_visibility_ladder_probe_stage1.json](../results/family_b_context_visibility_ladder_probe_stage1.json)
- Shortcut diagnostic JSON: [family_b_single_clue_shortcut_diagnostic_stage1.json](../results/family_b_single_clue_shortcut_diagnostic_stage1.json)
- Head grid JSON: [family_b_head_visibility_grid_probe_stage1.json](../results/family_b_head_visibility_grid_probe_stage1.json)
- Depth grid JSON: [family_b_depth_visibility_grid_probe_stage1.json](../results/family_b_depth_visibility_grid_probe_stage1.json)
