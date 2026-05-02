# Family B Visibility And Shortcut Memo

日期: 2026-04-20

主题: `When Does Family B Leave the Single-Clue Shortcut Regime and Enter Near-Compositional Use of Context?`

## 1. Research Goal

`Family A` helped us establish a clean single-clue context-usage story.

`Family B` was introduced to ask a sharper question:

`When the correct next token depends on combining two earlier clues, what changes the model from shortcut use of one clue to near-compositional use of both clues?`

This memo summarizes the first version of that answer.

## 2. Task Family

Family B is a shared-distribution synthetic suite where the correct next token depends on a `2 x 2 -> 4` mapping.

Example task family:

- `amber + fox -> den`
- `amber + bird -> nest`
- `silver + fox -> burrow`
- `silver + bird -> roost`

The key property is that:

- `clue_a` alone is insufficient
- `clue_b` alone is insufficient
- both clues are jointly sufficient

Current base scale:

- `8` task families
- `384` training sentences
- `128` validation sentences
- `128` held-out test sentences
- `64` held-out evaluation cases

Expanded `Stage 1` scale:

- `16` task families
- `768` training sentences
- `256` validation sentences
- `256` held-out test sentences
- `128` held-out evaluation cases

## 3. Protocol

The current protocol is:

- one shared model per condition
- held-out template split
- prompt-aligned validation checkpoint selection
- `5` representative seeds: `27, 37, 467, 1167, 1187`

This is more credible than the earlier easy shared-template setting because we are not evaluating on the same surface template combinations used during training.

## 4. Visibility Ladder

The most important protocol refinement was to stop treating Family B as a simple `seq_len = 2 vs 4` problem.

Family B prompt shape before the target is roughly:

`<bos> the clue_a clue_b verb prep article`

So the visibility ladder is:

- `seq_len = 2`: `0` clues visible
- `seq_len = 4`: only `clue_b` visible
- `seq_len = 5`: both `clue_a` and `clue_b` visible

Script:

- [family_b_context_visibility_ladder_probe.py](../experiments/family_b_context_visibility_ladder_probe.py)

Structured result:

- [family_b_context_visibility_ladder_probe.json](../results/family_b_context_visibility_ladder_probe.json)

Result:

- `0 clues visible`: `0.031 ± 0.000`
- `1 clue visible`: `0.313 ± 0.257`
- `2 clues visible`: `0.900 ± 0.102`

Broader supporting run on `10` seeds:

- `0 clues visible`: `0.031 ± 0.000`
- `1 clue visible`: `0.381 ± 0.200`
- `2 clues visible`: `0.900 ± 0.124`

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `0 clues visible`: `0.016 ± 0.000`
- `1 clue visible`: `0.481 ± 0.042`
- `2 clues visible`: `0.877 ± 0.132`

Interpretation:

`Family B is not just harder because it is bigger; it moves through distinct visibility regimes.`

The jump from one visible clue to two visible clues is much larger than the jump from zero visible clues to one visible clue.

Crucially, this ladder survives the first Family B scale-up instead of collapsing under a larger family set. That makes the result more credible as a research seed and less like a small-suite artifact.

## 5. Head And Depth Across Visibility Regimes

### 5.1 Heads

Script:

- [family_b_head_visibility_grid_probe.py](../experiments/family_b_head_visibility_grid_probe.py)

Structured result:

- [family_b_head_visibility_grid_probe.json](../results/family_b_head_visibility_grid_probe.json)

Result:

- `seq_len = 2`: `1 head = 0.031`, `2 heads = 0.031`
- `seq_len = 4`: `1 head = 0.219`, `2 heads = 0.313`
- `seq_len = 5`: `1 head = 0.709`, `2 heads = 0.900`

Interpretation:

`head structure matters mainly once the task exposes enough information to support composition.`

When no clue is visible, heads do not help. When both clues are visible, the head gap becomes clear.

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `seq_len = 2`: `1 head = 0.014`, `2 heads = 0.016`
- `seq_len = 4`: `1 head = 0.433`, `2 heads = 0.481`
- `seq_len = 5`: `1 head = 0.570`, `2 heads = 0.877`

This larger-suite result keeps the same qualitative story: head effects are weak when clues are missing, modest when only one clue is visible, and clearly stronger once both clues are visible.

### 5.2 Depth

Script:

- [family_b_depth_visibility_grid_probe.py](../experiments/family_b_depth_visibility_grid_probe.py)

Structured result:

- [family_b_depth_visibility_grid_probe.json](../results/family_b_depth_visibility_grid_probe.json)

Result:

- `seq_len = 2`: `1 layer = 0.022`, `2 layers = 0.031`
- `seq_len = 4`: `1 layer = 0.219`, `2 layers = 0.313`
- `seq_len = 5`: `1 layer = 0.378`, `2 layers = 0.900`

Interpretation:

`depth matters much more strongly once both clues are visible.`

This is stronger than the head pattern: at `seq_len = 5`, the depth gap is extremely large.

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `seq_len = 2`: `1 layer = 0.014`, `2 layers = 0.016`
- `seq_len = 4`: `1 layer = 0.209`, `2 layers = 0.481`
- `seq_len = 5`: `1 layer = 0.527`, `2 layers = 0.877`

The larger suite keeps the same depth pattern as well: depth matters little when clues are absent, more when one clue is visible, and much more once both clues are visible.

## 6. Single-Clue Shortcut Diagnostic

Script:

- [family_b_single_clue_shortcut_diagnostic.py](../experiments/family_b_single_clue_shortcut_diagnostic.py)

Structured result:

- [family_b_single_clue_shortcut_diagnostic.json](../results/family_b_single_clue_shortcut_diagnostic.json)

We grouped cases by `(task family, template, visible clue_b)` and asked:

- do the predictions collapse to one answer even when hidden `clue_a` changes?
- if so, is that collapse usually wrong?
- when do we see correct separation between the paired cases?

Result:

- `seq_len = 4`
  - accuracy: `0.313`
  - `prediction_collapse_rate = 1.000`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`

- `seq_len = 5`
  - accuracy: `0.900`
  - `prediction_collapse_rate = 0.163`
  - `shortcut_failure_rate = 0.163`
  - `correct_separation_rate = 0.819`

Broader supporting run on `10` seeds:

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.175`
  - `correct_separation_rate = 0.809`

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `seq_len = 4`
  - `shortcut_failure_rate = 1.000`
  - `correct_separation_rate = 0.000`
- `seq_len = 5`
  - `shortcut_failure_rate = 0.247`
  - `correct_separation_rate = 0.753`

Interpretation:

`At one visible clue, the model is in a stable single-clue shortcut regime.`

It does not merely perform partially. It collapses onto the visible clue and fails to separate the paired hidden-`clue_a` cases.

`At two visible clues, that shortcut regime largely breaks, and correct separation becomes common.`

This pattern also survives the first Family B scale-up: the larger suite still shows complete shortcut collapse at one visible clue and strong recovery once both clues are visible.

## 7. Best Current Conclusion

The strongest current Family B conclusion is:

`Family B performance is governed by a visibility-gated regime shift. With only one visible clue, the model enters a stable single-clue shortcut regime; once both clues are jointly visible, accuracy rises sharply and architecture effects become much more meaningful.`

This claim now rests on:

- the original `8`-family suite
- a broader `10`-seed support run
- a first scale-up to `16` task families
- and Stage 1 head/depth grids that preserve the same visibility-conditioned structure story

This is stronger than the earlier and more obvious statement that “longer context helps.”

## 8. Bridge To A More LLM-Like Tiny Backbone

To test whether the current Family B story is tied only to our original tiny transformer, we added a bridge backbone that keeps the task and protocol fixed but swaps the model for a more LLM-like tiny decoder-only transformer:

- `RoPE`
- `RMSNorm`
- `SwiGLU`
- still tiny: `d_model = 32`, `2 heads`, `2 layers`

Scripts:

- [family_b_bridge_visibility_probe.py](../experiments/family_b_bridge_visibility_probe.py)
- [family_b_bridge_shortcut_probe.py](../experiments/family_b_bridge_shortcut_probe.py)

Structured results:

- [family_b_bridge_visibility_probe.json](../results/family_b_bridge_visibility_probe.json)
- [family_b_bridge_shortcut_probe.json](../results/family_b_bridge_shortcut_probe.json)

On `Family B Stage 1`, the bridge result is:

- classic backbone
  - `0 clues visible = 0.016`
  - `1 clue visible = 0.481`
  - `2 clues visible = 0.877`
- modern bridge backbone
  - `0 clues visible = 0.016`
  - `1 clue visible = 0.500`
  - `2 clues visible = 1.000`

Shortcut comparison:

- classic backbone
  - `seq_len = 4`: `shortcut_failure_rate = 1.000`, `correct_separation_rate = 0.000`
  - `seq_len = 5`: `shortcut_failure_rate = 0.247`, `correct_separation_rate = 0.753`
- modern bridge backbone
  - `seq_len = 4`: `shortcut_failure_rate = 1.000`, `correct_separation_rate = 0.000`
  - `seq_len = 5`: `shortcut_failure_rate = 0.000`, `correct_separation_rate = 1.000`

Interpretation:

`The Family B regime story survives the bridge experiment, and becomes even cleaner under the more LLM-like tiny backbone.`

That means the current claim is no longer supported only inside one very specific toy architecture.

## 9. Why This Matters

This gives the project a sharper research identity.

The story is no longer just:

- longer context vs shorter context

It is now:

- visibility determines which behavioral regime the model enters
- architecture matters differently across those regimes
- composition should not be studied without first checking whether all required clues are even visible

That is a more research-like statement about context utilization than a generic “more context is better” observation.

## 10. Immediate Next Step

The most natural next step is to consolidate Family B as the current main result line:

- turn this memo into one clean main figure and result card
- use Family A as the clean foundation
- use Family B as the sharper regime/shortcut/composition claim

Secondary next steps:

- enlarge Family B
- add a cleaner task-family-level error taxonomy
- test whether the same regime story survives on a larger set of seeds or families
- build a more LLM-like bridge setting
