# Result Card: Family B Visibility And Shortcut Regimes

Date: 2026-04-20

## Question

On a two-clue held-out causal language-model task, what changes the model from shortcut use of one visible clue to near-compositional use of both clues?

## Task Family

Family B is a shared-distribution synthetic suite where the correct next token depends on combining two earlier clues.

Example family:

- `amber + fox -> den`
- `amber + bird -> nest`
- `silver + fox -> burrow`
- `silver + bird -> roost`

Current base scale:

- `8` task families
- `384 / 128 / 128` train/val/test sentences
- `64` held-out eval cases

Expanded `Stage 1` scale:

- `16` task families
- `768 / 256 / 256` train/val/test sentences
- `128` held-out eval cases

## Visibility Ladder

- `seq_len = 2`: `0` clues visible
- `seq_len = 4`: `1` clue visible
- `seq_len = 5`: `2` clues visible

## Fast Results

### Main Ladder

- `0 clues visible`: `0.031 ± 0.000`
- `1 clue visible`: `0.313 ± 0.257`
- `2 clues visible`: `0.900 ± 0.102`

Interpretation: `Family B exhibits a visibility-gated regime shift.`

Extended support run on `10` seeds:

- `0 clues visible`: `0.031 ± 0.000`
- `1 clue visible`: `0.381 ± 0.200`
- `2 clues visible`: `0.900 ± 0.124`

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `0 clues visible`: `0.016 ± 0.000`
- `1 clue visible`: `0.481 ± 0.042`
- `2 clues visible`: `0.877 ± 0.132`

### Heads Across The Ladder

- `seq_len = 2`: `1 head = 0.031`, `2 heads = 0.031`
- `seq_len = 4`: `1 head = 0.219`, `2 heads = 0.313`
- `seq_len = 5`: `1 head = 0.709`, `2 heads = 0.900`

Interpretation: `head structure matters most once both clues are visible.`

Expanded `Stage 1` support:

- `seq_len = 2`: `1 head = 0.014`, `2 heads = 0.016`
- `seq_len = 4`: `1 head = 0.433`, `2 heads = 0.481`
- `seq_len = 5`: `1 head = 0.570`, `2 heads = 0.877`

### Depth Across The Ladder

- `seq_len = 2`: `1 layer = 0.022`, `2 layers = 0.031`
- `seq_len = 4`: `1 layer = 0.219`, `2 layers = 0.313`
- `seq_len = 5`: `1 layer = 0.378`, `2 layers = 0.900`

Interpretation: `depth becomes much more important once the full composition problem is exposed.`

Expanded `Stage 1` support:

- `seq_len = 2`: `1 layer = 0.014`, `2 layers = 0.016`
- `seq_len = 4`: `1 layer = 0.209`, `2 layers = 0.481`
- `seq_len = 5`: `1 layer = 0.527`, `2 layers = 0.877`

### Shortcut Diagnostic

At `seq_len = 4`:

- `shortcut_failure_rate = 1.000`
- `correct_separation_rate = 0.000`

At `seq_len = 5`:

- `shortcut_failure_rate = 0.163`
- `correct_separation_rate = 0.819`

Extended support run on `10` seeds:

- `seq_len = 4`: `shortcut_failure_rate = 1.000`, `correct_separation_rate = 0.000`
- `seq_len = 5`: `shortcut_failure_rate = 0.175`, `correct_separation_rate = 0.809`

Expanded `Stage 1` support on `16` task families and `5` representative seeds:

- `seq_len = 4`: `shortcut_failure_rate = 1.000`, `correct_separation_rate = 0.000`
- `seq_len = 5`: `shortcut_failure_rate = 0.247`, `correct_separation_rate = 0.753`

Interpretation: `one visible clue induces a stable single-clue shortcut regime; two visible clues largely break that regime.`

## Conclusion

`With one visible clue, the model falls into a single-clue shortcut regime; with two visible clues, it moves toward near-compositional success and reveals stronger head/depth effects.`

## Bridge Result

We also now have a first bridge to a more LLM-like tiny backbone:

- classic Stage 1 ladder:
  - `0 clues = 0.016`
  - `1 clue = 0.481`
  - `2 clues = 0.877`
- modern bridge Stage 1 ladder:
  - `0 clues = 0.016`
  - `1 clue = 0.500`
  - `2 clues = 1.000`

Shortcut comparison:

- classic:
  - `seq_len = 4`: `shortcut_failure_rate = 1.000`
  - `seq_len = 5`: `shortcut_failure_rate = 0.247`
- modern bridge:
  - `seq_len = 4`: `shortcut_failure_rate = 1.000`
  - `seq_len = 5`: `shortcut_failure_rate = 0.000`

Interpretation: `The Family B visibility/shortcut story survives the first more LLM-like tiny backbone, and becomes even cleaner there.`

## Artifacts

- Main figure: [family_b_main_figure.png](family_b_main_figure.png)
- Main memo: [family-b-visibility-and-shortcut-memo.md](../memos/family-b-visibility-and-shortcut-memo.md)
- Visibility ladder: [family_b_context_visibility_ladder_probe.json](family_b_context_visibility_ladder_probe.json)
- Stage 1 visibility ladder: [family_b_context_visibility_ladder_probe_stage1.json](family_b_context_visibility_ladder_probe_stage1.json)
- Head grid: [family_b_head_visibility_grid_probe.json](family_b_head_visibility_grid_probe.json)
- Stage 1 head grid: [family_b_head_visibility_grid_probe_stage1.json](family_b_head_visibility_grid_probe_stage1.json)
- Depth grid: [family_b_depth_visibility_grid_probe.json](family_b_depth_visibility_grid_probe.json)
- Stage 1 depth grid: [family_b_depth_visibility_grid_probe_stage1.json](family_b_depth_visibility_grid_probe_stage1.json)
- Shortcut diagnostic: [family_b_single_clue_shortcut_diagnostic.json](family_b_single_clue_shortcut_diagnostic.json)
- Stage 1 shortcut diagnostic: [family_b_single_clue_shortcut_diagnostic_stage1.json](family_b_single_clue_shortcut_diagnostic_stage1.json)
- Extended support: [family_b_extended_support_probe.json](family_b_extended_support_probe.json)
- Bridge visibility: [family_b_bridge_visibility_probe.json](family_b_bridge_visibility_probe.json)
- Bridge shortcut: [family_b_bridge_shortcut_probe.json](family_b_bridge_shortcut_probe.json)
