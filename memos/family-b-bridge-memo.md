# Family B Bridge Memo

日期: 2026-04-20

主题：`Does the Family B shortcut/composition story survive under a more LLM-like tiny backbone?`

## 1. Motivation

By this point, the main `Family B` story was already supported by:

- the base suite
- a broader `10`-seed run
- a `Stage 1` scale-up to `16` task families
- head/depth grids across the visibility ladder

The next obvious question was:

`Is this story tied only to our original tiny transformer, or does it survive under a more LLM-like tiny backbone?`

That is the purpose of the bridge experiment.

## 2. Bridge Design

We kept the following fixed:

- `Family B Stage 1`
- held-out template protocol
- prompt-aligned checkpoint selection
- same seed set: `27, 37, 467, 1167, 1187`
- same key probes:
  - visibility ladder
  - shortcut diagnostic

We changed only the backbone.

### Classic Backbone

- learned absolute positional embeddings
- `LayerNorm`
- `ReLU` MLP
- standard multi-head attention

### Modern Bridge Backbone

- `RoPE`
- `RMSNorm`
- `SwiGLU`
- still tiny and controlled:
  - `d_model = 32`
  - `2 heads`
  - `2 layers`

The bridge backbone is implemented here:

- [modern_tiny_transformer.py](../models/modern_tiny_transformer.py)

Bridge probes:

- [family_b_bridge_visibility_probe.py](../experiments/family_b_bridge_visibility_probe.py)
- [family_b_bridge_shortcut_probe.py](../experiments/family_b_bridge_shortcut_probe.py)

Structured results:

- [family_b_bridge_visibility_probe.json](../results/family_b_bridge_visibility_probe.json)
- [family_b_bridge_shortcut_probe.json](../results/family_b_bridge_shortcut_probe.json)

## 3. Visibility Ladder Result

### Classic Backbone

- `seq_len = 2`: `0.016`
- `seq_len = 4`: `0.481`
- `seq_len = 5`: `0.877`

### Modern Bridge Backbone

- `seq_len = 2`: `0.016`
- `seq_len = 4`: `0.500`
- `seq_len = 5`: `1.000`

Interpretation:

`The Family B visibility ladder survives the bridge experiment, and is even cleaner under the more LLM-like backbone.`

The qualitative regime story remains the same:

- no clues visible: almost complete failure
- one clue visible: stable partial success
- two clues visible: strong jump into near-compositional success

## 4. Shortcut Diagnostic Result

### Classic Backbone

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.247`
  - `correct_separation_rate = 0.753`

### Modern Bridge Backbone

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.000`
  - `correct_separation_rate = 1.000`

Interpretation:

`The single-clue shortcut regime survives the bridge experiment as well, and its breakdown at two visible clues becomes perfectly clean under the modern tiny backbone.`

## 5. What This Changes

Before the bridge experiment, the strongest honest statement was:

`Family B has a promising visibility/shortcut/composition story in a tiny controlled transformer lab.`

After the bridge experiment, the stronger statement is:

`That story is not supported only inside one very specific toy backbone; it survives when we move to a more LLM-like tiny decoder-only transformer.`

This does not make the project “realistic” in the full LLM sense.  
But it does materially improve its external credibility.

## 6. Best Current Use Of The Bridge Result

The bridge result should not replace the main `Family B` line.  
Instead, it should be used as:

- a credibility enhancer when asking researchers for feedback
- a supporting argument that the project is not just a one-backbone curiosity
- a first step toward more paper-grade external validity

## 7. Best Current Conclusion

`The Family B visibility-gated shortcut/composition story survives a more LLM-like tiny bridge backbone, and becomes even cleaner there.`

That makes the current project more plausible as a paper seed rather than just a well-instrumented toy experiment.
