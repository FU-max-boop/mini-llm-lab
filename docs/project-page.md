# mini-llm-lab: When Do Tiny Causal Transformers Really Use Context?

`mini-llm-lab` studies a small but important question:

`When does a causal language model genuinely use earlier context, and when does it rely on a shortcut?`

## Short Abstract

I build controlled tiny causal-LM experiments to study context utilization, shortcut regimes, and compositional behavior. The current main result comes from `Family B`, a two-clue held-out task family where the correct next token depends on combining two earlier clues. The evidence suggests a visibility-gated transition: with one visible clue, the model enters a stable single-clue shortcut regime; with both clues visible, it moves toward near-compositional use of context.

## Why This Matters

Large language models often appear to use context, but a successful output does not always mean the model used the right information. Controlled synthetic tasks let us ask a sharper question:

`What changes when the model has partial evidence versus complete evidence?`

This project studies that question in a small causal-transformer setting where the data, model, metrics, and failure cases are inspectable.

## Task Setup

`Family B` is a two-clue composition task.

Example:

```text
amber + fox  -> den
amber + bird -> nest
silver + fox -> burrow
silver + bird -> roost
```

The target cannot be determined from only `amber/silver` or only `fox/bird`. The model must combine both earlier clues.

## Visibility Ladder

The main protocol compares three visible-context regimes:

```text
seq_len = 2 -> 0 clues visible
seq_len = 4 -> 1 clue visible
seq_len = 5 -> 2 clues visible
```

This separates:

- local suffix guessing
- partial single-clue shortcut use
- full two-clue composition

## Main Result

On `Family B Stage 1`, with `16` task families and `128` held-out eval cases:

| Visibility condition | Accuracy |
|---|---:|
| `0` clues visible | `0.016 +/- 0.000` |
| `1` clue visible | `0.500 +/- 0.000` |
| `2` clues visible | `0.980 +/- 0.041` |

The shortcut diagnostic strengthens the interpretation:

| Condition | Shortcut failure rate | Correct separation rate |
|---|---:|---:|
| `1` clue visible | `1.000` | `0.000` |
| `2` clues visible | `0.041` | `0.959` |

The model does not simply improve smoothly with longer context. It changes regime: one clue leads to a stable shortcut; two clues make near-compositional behavior possible.

## Architecture Interaction

Head and depth effects are much stronger when both clues are visible.

On `Family B Stage 1`:

| Probe | `seq_len = 2` | `seq_len = 4` | `seq_len = 5` |
|---|---:|---:|---:|
| `1 head -> 2 heads` | `0.016 -> 0.016` | `0.295 -> 0.500` | `0.583 -> 0.980` |
| `1 layer -> 2 layers` | `0.013 -> 0.016` | `0.209 -> 0.500` | `0.636 -> 0.980` |

Interpretation:

`Architecture helps most once the task exposes enough information for composition to be possible.`

## Modern Backbone Bridge

The project also includes a first bridge to a more LLM-like tiny decoder-only backbone:

- `RoPE`
- `RMSNorm`
- `SwiGLU`

On the same `Family B Stage 1` protocol:

| Backbone | `0` clues | `1` clue | `2` clues |
|---|---:|---:|---:|
| classic tiny transformer | `0.016` | `0.500` | `0.980` |
| modern tiny bridge | `0.016` | `0.500` | `1.000` |

Shortcut comparison:

| Backbone | `seq_len = 4` shortcut failure | `seq_len = 5` shortcut failure |
|---|---:|---:|
| classic | `1.000` | `0.041` |
| modern bridge | `1.000` | `0.000` |

This does not prove the claim at large-model scale, but it shows the current story is not tied only to one tiny classic backbone.

## Current Claim

`Tiny causal transformers enter different context-use regimes depending on clue visibility. In Family B, one visible clue induces a stable shortcut regime, while jointly visible clues enable near-compositional use of context. Architecture effects become much stronger once the model is in the higher-visibility regime.`

## Limitations

This is still a research seed.

- The setting is tiny and synthetic.
- The task suite is smaller than paper-scale synthetic benchmarks.
- The modern-backbone bridge is still narrow.
- The project needs a larger benchmark-style expansion before making a stronger paper claim.

## Next Step

The next decisive step is to turn `Family B` into a cleaner reusable benchmark:

- task generator
- baseline configs
- main reproduction script
- result-card generator
- main figure generator
- benchmark-style documentation

## Links

- Public README: [../README.md](../README.md)
- Main result card: [../results/family_b_main_result_card.md](../results/family_b_main_result_card.md)
- Main memo: [../memos/family-b-visibility-and-shortcut-memo.md](../memos/family-b-visibility-and-shortcut-memo.md)
- Bridge memo: [../memos/family-b-bridge-memo.md](../memos/family-b-bridge-memo.md)
- Claim audit: [../results/family_b_claim_audit.md](../results/family_b_claim_audit.md)
