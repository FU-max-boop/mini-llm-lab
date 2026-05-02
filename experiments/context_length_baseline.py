from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Iterable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import FamilyASuite, build_family_a_suite
from experiments.common import (
    ExperimentMetadata,
    ExperimentResult,
    FailureCase,
    format_top,
    save_json_payload,
    save_pairwise_results,
)
from models import TinyTransformerConfig, TinyTransformerLM, generate_transformer_tokens

EXPERIMENT_NAME = "context_length_baseline"
QUESTION = (
    "When the correct next token depends on an earlier clue, does longer visible "
    "context reduce systematic next-token errors in a tiny causal transformer?"
)
HYPOTHESIS = (
    "Longer visible context should help when the next token depends on earlier clues."
)
CHANGED_VARIABLE = "seq_len"
BASELINE_DESC = "baseline = seq_len 2"
VARIATION_DESC = "variation = seq_len 4"
SINGLE_BATCH_SIZE = 4
HELDOUT_BATCH_SIZE = 32
SINGLE_MAX_EPOCHS = 300
HELDOUT_MAX_EPOCHS = 240
HELDOUT_MIN_EPOCHS = 40
HELDOUT_EARLY_STOP_PATIENCE = 40

SINGLE_MODEL_CONFIG = TinyTransformerConfig(
    vocab_size=0,
    d_model=12,
    num_heads=1,
    num_layers=1,
    max_seq_len=4,
    use_positional_embeddings=False,
)

RESEARCH_BASE_CONFIG = TinyTransformerConfig(
    vocab_size=0,
    d_model=32,
    num_heads=2,
    num_layers=2,
    max_seq_len=4,
    use_positional_embeddings=True,
)


@dataclass
class SuiteCaseResult:
    case_id: str
    clue_token: str
    correct_token: str
    predicted_token: str
    foil_token: str
    correct_prob: float
    foil_prob: float
    margin: float
    is_correct: bool
    top_predictions: list[tuple[str, float]]
    generation: list[str]


@dataclass
class SuiteAggregate:
    accuracy: float
    avg_correct_prob: float
    avg_margin: float
    num_cases: int
    num_failures: int


@dataclass
class SuiteExperimentResult:
    label: str
    seq_len: int
    num_train_examples: int
    num_val_examples: int
    loss_log: list[tuple[int, float]]
    val_loss_log: list[tuple[int, float]]
    best_epoch: int | None
    aggregate: SuiteAggregate
    case_results: list[SuiteCaseResult]


def build_vocab(tokens: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    token_to_id = {token: idx for idx, token in enumerate(tokens)}
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return token_to_id, id_to_token


def encode(tokens: list[str], token_to_id: dict[str, int]) -> list[int]:
    return [token_to_id[token] for token in tokens]


def decode(token_ids: list[int], id_to_token: dict[int, str]) -> list[str]:
    return [id_to_token[token_id] for token_id in token_ids]


def build_lm_examples(
    token_ids: list[int], seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for start in range(len(token_ids) - seq_len):
        inputs.append(token_ids[start : start + seq_len])
        targets.append(token_ids[start + 1 : start + seq_len + 1])
    return torch.tensor(inputs), torch.tensor(targets)


def build_dataloader(
    token_ids: list[int],
    seq_len: int,
    *,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> tuple[DataLoader, int]:
    input_ids, target_ids = build_lm_examples(token_ids, seq_len)
    dataset = TensorDataset(input_ids, target_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )
    return dataloader, int(input_ids.size(0))


def compute_average_loss(
    model: TinyTransformerLM, dataloader: Iterable, vocab_size: int
) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            _, _, _, logits = model(batch_x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size), batch_y.reshape(-1)
            )
            total_loss += float(loss.item())
            num_batches += 1
    return total_loss / max(num_batches, 1)


def next_token_topk(
    model: TinyTransformerLM,
    prompt_ids: list[int],
    seq_len: int,
    id_to_token: dict[int, str],
    k: int = 3,
) -> list[tuple[str, float]]:
    model.eval()
    context = prompt_ids[-seq_len:]
    context_tensor = torch.tensor([context], dtype=torch.long)
    with torch.no_grad():
        _, _, _, logits = model(context_tensor)
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        values, indices = torch.topk(probs, k=k, dim=-1)
    return [
        (id_to_token[int(token_id)], float(prob))
        for token_id, prob in zip(indices[0], values[0])
    ]


def train_experiment(
    *,
    label: str,
    corpus_ids: list[int],
    val_corpus_ids: list[int] | None,
    seq_len: int,
    vocab_size: int,
    model_config: TinyTransformerConfig,
    seed: int = 7,
    batch_size: int = SINGLE_BATCH_SIZE,
    max_epochs: int = SINGLE_MAX_EPOCHS,
    min_epochs: int = 0,
    early_stop_patience: int | None = None,
    learning_rate: float = 0.01,
    grad_clip_norm: float | None = None,
) -> tuple[ExperimentResult, TinyTransformerLM]:
    shuffle_generator = torch.Generator().manual_seed(seed)
    dataloader, num_train_examples = build_dataloader(
        corpus_ids,
        seq_len,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
    )
    val_loader = None
    num_val_examples = 0
    if val_corpus_ids is not None:
        val_loader, num_val_examples = build_dataloader(
            val_corpus_ids, seq_len, batch_size=batch_size, shuffle=False
        )

    torch.manual_seed(seed)
    model = TinyTransformerLM(
        vocab_size=vocab_size,
        d_model=model_config.d_model,
        num_heads=model_config.num_heads,
        num_layers=model_config.num_layers,
        max_seq_len=model_config.max_seq_len,
        use_positional_embeddings=model_config.use_positional_embeddings,
        mlp_ratio=model_config.mlp_ratio,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    checkpoints = {0, 9, 39, 119, 299}
    loss_log: list[tuple[int, float]] = []
    val_loss_log: list[tuple[int, float]] = []
    best_epoch: int | None = None
    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(max_epochs):
        model.train()
        epoch_train_loss = 0.0
        num_train_batches = 0
        for train_x, train_y in dataloader:
            optimizer.zero_grad()
            _, _, _, logits = model(train_x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size), train_y.reshape(-1)
            )
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            epoch_train_loss += float(loss.item())
            num_train_batches += 1
        avg_train_loss = epoch_train_loss / max(num_train_batches, 1)

        avg_val_loss = None
        if val_loader is not None:
            avg_val_loss = compute_average_loss(model, val_loader, vocab_size)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                best_state_dict = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                epochs_without_improvement += 1
        if epoch in checkpoints:
            loss_log.append((epoch + 1, avg_train_loss))
            if avg_val_loss is not None:
                val_loss_log.append((epoch + 1, avg_val_loss))

        if (
            val_loader is not None
            and early_stop_patience is not None
            and (epoch + 1) >= min_epochs
            and epochs_without_improvement >= early_stop_patience
        ):
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    seed_result = ExperimentResult(
        label=label,
        seq_len=seq_len,
        num_examples=num_train_examples,
        loss_log=loss_log,
        val_loss_log=val_loss_log or None,
        best_epoch=best_epoch,
        cat_top=[],
        dog_top=[],
        cat_gen=[],
        dog_gen=[],
        num_val_examples=num_val_examples,
    )
    return seed_result, model


def evaluate_single_corpus(
    *,
    model: TinyTransformerLM,
    result: ExperimentResult,
    seq_len: int,
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
) -> ExperimentResult:
    cat_prompt = encode(["<bos>", "the", "cat", "sat", "on", "the"], token_to_id)
    dog_prompt = encode(["<bos>", "the", "dog", "sat", "on", "the"], token_to_id)
    cat_top = next_token_topk(model, cat_prompt, seq_len=seq_len, id_to_token=id_to_token, k=3)
    dog_top = next_token_topk(model, dog_prompt, seq_len=seq_len, id_to_token=id_to_token, k=3)
    cat_gen = decode(
        generate_transformer_tokens(model, cat_prompt, seq_len=seq_len, steps=2),
        id_to_token,
    )
    dog_gen = decode(
        generate_transformer_tokens(model, dog_prompt, seq_len=seq_len, steps=2),
        id_to_token,
    )

    return ExperimentResult(
        label=result.label,
        seq_len=result.seq_len,
        num_examples=result.num_examples,
        loss_log=result.loss_log,
        cat_top=cat_top,
        dog_top=dog_top,
        cat_gen=cat_gen,
        dog_gen=dog_gen,
        val_loss_log=result.val_loss_log,
        best_epoch=result.best_epoch,
        num_val_examples=result.num_val_examples,
    )


def evaluate_suite_case(
    *,
    model: TinyTransformerLM,
    case_prompt_tokens: list[str],
    correct_token: str,
    candidate_tokens: list[str],
    seq_len: int,
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
) -> SuiteCaseResult:
    prompt_ids = encode(case_prompt_tokens, token_to_id)
    context_tensor = torch.tensor([prompt_ids[-seq_len:]], dtype=torch.long)
    with torch.no_grad():
        _, _, _, logits = model(context_tensor)
        probs = torch.softmax(logits[:, -1, :], dim=-1)[0]

    top_values, top_indices = torch.topk(probs, k=min(5, probs.size(0)))
    top_predictions = [
        (id_to_token[int(token_id)], float(prob))
        for token_id, prob in zip(top_indices, top_values)
    ]
    predicted_token = id_to_token[int(torch.argmax(probs).item())]
    correct_prob = float(probs[token_to_id[correct_token]].item())

    rival_token = ""
    rival_prob = float("-inf")
    for token in candidate_tokens:
        if token == correct_token:
            continue
        prob = float(probs[token_to_id[token]].item())
        if prob > rival_prob:
            rival_prob = prob
            rival_token = token

    generation = decode(
        generate_transformer_tokens(model, prompt_ids, seq_len=seq_len, steps=2),
        id_to_token,
    )
    return SuiteCaseResult(
        case_id="",
        clue_token="",
        correct_token=correct_token,
        predicted_token=predicted_token,
        foil_token=rival_token,
        correct_prob=correct_prob,
        foil_prob=rival_prob,
        margin=correct_prob - rival_prob,
        is_correct=predicted_token == correct_token,
        top_predictions=top_predictions,
        generation=generation,
    )


def evaluate_suite(
    *,
    model: TinyTransformerLM,
    result: ExperimentResult,
    suite: FamilyASuite,
    seq_len: int,
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
) -> SuiteExperimentResult:
    case_results: list[SuiteCaseResult] = []
    for case in suite.eval_cases:
        base_case = evaluate_suite_case(
            model=model,
            case_prompt_tokens=case.prompt_tokens,
            correct_token=case.target_token,
            candidate_tokens=case.candidate_tokens,
            seq_len=seq_len,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
        )
        case_results.append(
            SuiteCaseResult(
                case_id=f"{case.task_id}:{case.case_id}",
                clue_token=case.clue_token,
                correct_token=base_case.correct_token,
                predicted_token=base_case.predicted_token,
                foil_token=base_case.foil_token,
                correct_prob=base_case.correct_prob,
                foil_prob=base_case.foil_prob,
                margin=base_case.margin,
                is_correct=base_case.is_correct,
                top_predictions=base_case.top_predictions,
                generation=base_case.generation,
            )
        )

    num_cases = len(case_results)
    aggregate = SuiteAggregate(
        accuracy=sum(1 for case in case_results if case.is_correct) / num_cases,
        avg_correct_prob=sum(case.correct_prob for case in case_results) / num_cases,
        avg_margin=sum(case.margin for case in case_results) / num_cases,
        num_cases=num_cases,
        num_failures=sum(1 for case in case_results if not case.is_correct),
    )
    return SuiteExperimentResult(
        label=result.label,
        seq_len=result.seq_len,
        num_train_examples=result.num_examples,
        num_val_examples=result.num_val_examples,
        loss_log=result.loss_log,
        val_loss_log=result.val_loss_log or [],
        best_epoch=result.best_epoch,
        aggregate=aggregate,
        case_results=case_results,
    )


def summarize_suite_by_task(
    *, result: SuiteExperimentResult, suite: FamilyASuite
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for task_id in suite.task_ids:
        task_cases = [case for case in result.case_results if case.case_id.startswith(f"{task_id}:")]
        num_cases = len(task_cases)
        summary[task_id] = {
            "accuracy": sum(1 for case in task_cases if case.is_correct) / num_cases,
            "avg_margin": sum(case.margin for case in task_cases) / num_cases,
        }
    return summary


def run_single_mode(*, seed: int = 7) -> None:
    corpus_tokens = [
        "<bos>",
        "the",
        "cat",
        "sat",
        "on",
        "the",
        "mat",
        ".",
        "<bos>",
        "the",
        "dog",
        "sat",
        "on",
        "the",
        "rug",
        ".",
        "<bos>",
        "the",
        "cat",
        "sat",
        "on",
        "the",
        "mat",
        ".",
        "<bos>",
        "the",
        "dog",
        "sat",
        "on",
        "the",
        "rug",
        ".",
    ]
    tokens = ["<bos>", "the", "cat", "dog", "sat", "on", "mat", "rug", "."]
    token_to_id, id_to_token = build_vocab(tokens)
    corpus_ids = encode(corpus_tokens, token_to_id)
    metadata = ExperimentMetadata(
        experiment_name=EXPERIMENT_NAME,
        question=QUESTION,
        hypothesis=HYPOTHESIS,
        changed_variable=CHANGED_VARIABLE,
        baseline=BASELINE_DESC,
        variation=VARIATION_DESC,
        key_ambiguity=(
            "after '... sat on the', the next token depends on whether earlier "
            "context said 'cat' or 'dog'"
        ),
    )
    failure_case = FailureCase(
        setting="baseline with seq_len = 2",
        prompt_suffix=["on", "the"],
        why_it_fails=(
            "the visible context does not include the earlier disambiguating clue "
            "'cat' or 'dog', so the model cannot reliably separate 'mat' from 'rug'"
        ),
    )

    print("STEP 1: EXPERIMENT QUESTION")
    print(f"  question = {metadata.question}")
    print(f"  hypothesis = {metadata.hypothesis}")
    print(f"  changed variable = {metadata.changed_variable}")
    print(f"  {metadata.baseline}")
    print(f"  {metadata.variation}")
    print()

    print("STEP 2: SHARED CORPUS")
    print(f"  corpus_tokens = {corpus_tokens}")
    print(f"  key ambiguity = {metadata.key_ambiguity}")
    print(
        "  model = "
        f"{SINGLE_MODEL_CONFIG.num_layers}-layer, "
        f"{SINGLE_MODEL_CONFIG.num_heads}-head, "
        f"d_model={SINGLE_MODEL_CONFIG.d_model}, "
        f"positional_embeddings={SINGLE_MODEL_CONFIG.use_positional_embeddings}"
    )
    print()

    baseline_seed, baseline_model = train_experiment(
        label="baseline",
        corpus_ids=corpus_ids,
        seq_len=2,
        vocab_size=len(tokens),
        model_config=SINGLE_MODEL_CONFIG,
        seed=seed,
        batch_size=SINGLE_BATCH_SIZE,
        max_epochs=SINGLE_MAX_EPOCHS,
    )
    variation_seed, variation_model = train_experiment(
        label="variation",
        corpus_ids=corpus_ids,
        seq_len=4,
        vocab_size=len(tokens),
        model_config=SINGLE_MODEL_CONFIG,
        seed=seed,
        batch_size=SINGLE_BATCH_SIZE,
        max_epochs=SINGLE_MAX_EPOCHS,
    )
    baseline = evaluate_single_corpus(
        model=baseline_model,
        result=baseline_seed,
        seq_len=2,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )
    variation = evaluate_single_corpus(
        model=variation_model,
        result=variation_seed,
        seq_len=4,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )

    print("STEP 3: LOSS LOG")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        for epoch, loss in result.loss_log:
            print(f"    epoch {epoch:03d}: loss = {loss:.4f}")
    print()

    print("STEP 4: NEXT-TOKEN CHECK ON KEY PROMPTS")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        print(f"    prompt '<bos> the cat sat on the' -> {format_top(result.cat_top)}")
        print(f"    prompt '<bos> the dog sat on the' -> {format_top(result.dog_top)}")
    print()

    print("STEP 5: GENERATION SAMPLES")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        print(f"    cat prompt generation = {result.cat_gen}")
        print(f"    dog prompt generation = {result.dog_gen}")
    print()

    print("STEP 6: FAILURE ANALYSIS")
    print("  baseline failure pattern:")
    print("    with seq_len = 2, both prompts end in the same visible context ['on', 'the']")
    print("    so the model often cannot separate 'mat' from 'rug' well")
    print("  variation improvement:")
    print("    with seq_len = 4, the visible context includes 'cat' or 'dog'")
    print("    so the model can use earlier clues to predict the right noun more confidently")
    print("    it is still not perfectly certain, which is a good reminder that better context helps but does not make the toy model perfect")
    print()

    output_path = save_pairwise_results(
        results_dir=RESULTS_DIR,
        metadata=metadata,
        corpus_tokens=corpus_tokens,
        baseline=baseline,
        variation=variation,
        failure_case=failure_case,
    )
    print("STEP 7: SAVED RESULT")
    print(f"  saved_json = {output_path}")


def run_suite_mode(*, seed: int = 7) -> None:
    suite = build_family_a_suite(
        train_repeats_per_template=4,
        val_repeats=2,
        test_repeats=2,
    )
    experiment_name = "context_length_family_a_suite"
    token_to_id, id_to_token = build_vocab(suite.vocab_tokens)
    train_corpus_ids = encode(suite.train_corpus_tokens, token_to_id)
    val_corpus_ids = encode(suite.val_corpus_tokens, token_to_id)

    print("STEP 1: EXPERIMENT QUESTION")
    print(f"  question = {QUESTION}")
    print(f"  hypothesis = {HYPOTHESIS}")
    print(f"  changed variable = {CHANGED_VARIABLE}")
    print(f"  {BASELINE_DESC}")
    print(f"  {VARIATION_DESC}")
    print()

    print("STEP 2: TASK SUITE")
    print(f"  suite_name = {suite.name}")
    print(f"  description = {suite.description}")
    print(f"  num_task_instances = {len(suite.task_ids)}")
    print(f"  num_training_sentences = {len(suite.train_corpus_tokens) // 8}")
    print(f"  num_validation_sentences = {len(suite.val_corpus_tokens) // 8}")
    print(f"  num_test_sentences = {len(suite.test_corpus_tokens) // 8}")
    print(f"  num_eval_cases = {len(suite.eval_cases)}")
    print(
        "  train_templates = "
        + ", ".join(
            f"{template.verb_token}/{template.prep_token}/{template.article_token}"
            for template in suite.train_templates
        )
    )
    print(
        "  validation_templates = "
        + ", ".join(
            f"{template.verb_token}/{template.prep_token}/{template.article_token}"
            for template in suite.val_templates
        )
    )
    print(
        "  test_templates = "
        + ", ".join(
            f"{template.verb_token}/{template.prep_token}/{template.article_token}"
            for template in suite.test_templates
        )
    )
    print(
        "  research_base_model = "
        f"{RESEARCH_BASE_CONFIG.num_layers}-layer, "
        f"{RESEARCH_BASE_CONFIG.num_heads}-head, "
        f"d_model={RESEARCH_BASE_CONFIG.d_model}, "
        f"positional_embeddings={RESEARCH_BASE_CONFIG.use_positional_embeddings}"
    )
    print()

    baseline_seed, baseline_model = train_experiment(
        label="baseline",
        corpus_ids=train_corpus_ids,
        val_corpus_ids=val_corpus_ids,
        seq_len=2,
        vocab_size=len(suite.vocab_tokens),
        model_config=RESEARCH_BASE_CONFIG,
        seed=seed,
        batch_size=HELDOUT_BATCH_SIZE,
        max_epochs=HELDOUT_MAX_EPOCHS,
        min_epochs=HELDOUT_MIN_EPOCHS,
        early_stop_patience=HELDOUT_EARLY_STOP_PATIENCE,
    )
    variation_seed, variation_model = train_experiment(
        label="variation",
        corpus_ids=train_corpus_ids,
        val_corpus_ids=val_corpus_ids,
        seq_len=4,
        vocab_size=len(suite.vocab_tokens),
        model_config=RESEARCH_BASE_CONFIG,
        seed=seed,
        batch_size=HELDOUT_BATCH_SIZE,
        max_epochs=HELDOUT_MAX_EPOCHS,
        min_epochs=HELDOUT_MIN_EPOCHS,
        early_stop_patience=HELDOUT_EARLY_STOP_PATIENCE,
    )
    baseline = evaluate_suite(
        model=baseline_model,
        result=baseline_seed,
        suite=suite,
        seq_len=2,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )
    variation = evaluate_suite(
        model=variation_model,
        result=variation_seed,
        suite=suite,
        seq_len=4,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )

    baseline_task_summary = summarize_suite_by_task(result=baseline, suite=suite)
    variation_task_summary = summarize_suite_by_task(result=variation, suite=suite)

    print("STEP 3: LOSS LOG")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        for epoch, loss in result.loss_log:
            print(f"    epoch {epoch:03d}: loss = {loss:.4f}")
        if result.val_loss_log:
            print(f"    best_epoch_by_val = {result.best_epoch}")
            for epoch, loss in result.val_loss_log:
                print(f"    val epoch {epoch:03d}: loss = {loss:.4f}")
    print()

    print("STEP 4: FAMILY-LEVEL METRICS")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        print(f"    accuracy = {result.aggregate.accuracy:.3f}")
        print(f"    avg_correct_prob = {result.aggregate.avg_correct_prob:.3f}")
        print(f"    avg_margin = {result.aggregate.avg_margin:.3f}")
        print(f"    failures = {result.aggregate.num_failures}/{result.aggregate.num_cases}")
    print()

    print("STEP 5: PER-CASE CHECKS")
    for result in (baseline, variation):
        print(f"  {result.label} (seq_len={result.seq_len}):")
        for case in result.case_results:
            print(
                "    "
                f"{case.case_id}: pred={case.predicted_token}, "
                f"correct={case.correct_token}, foil={case.foil_token}, "
                f"margin={case.margin:.3f}, top={format_top(case.top_predictions[:3])}"
            )
    print()

    print("STEP 6: PER-TASK SUMMARY")
    for label, summary in (("baseline", baseline_task_summary), ("variation", variation_task_summary)):
        print(f"  {label}:")
        for task_id, task_stats in summary.items():
            print(
                f"    {task_id}: accuracy={task_stats['accuracy']:.3f}, "
                f"avg_margin={task_stats['avg_margin']:.3f}"
            )
    print()

    hardest_baseline = min(baseline.case_results, key=lambda case: case.margin)
    hardest_variation = min(variation.case_results, key=lambda case: case.margin)
    print("STEP 7: FAILURE ANALYSIS")
    print("  why the suite matters:")
    print("    this protocol now trains one shared model per condition on one shared Family A train split")
    print("    selects the checkpoint by validation loss")
    print("    and evaluates on a held-out test template combination built from seen tokens")
    print("  why the held-out split matters:")
    print("    the model is no longer judged only on the same surface template it trained on")
    print("    so the result is closer to a small generalization test than a pure memorization probe")
    print("  hardest baseline case:")
    print(
        f"    {hardest_baseline.case_id}: "
        f"pred={hardest_baseline.predicted_token}, correct={hardest_baseline.correct_token}, "
        f"foil={hardest_baseline.foil_token}, margin={hardest_baseline.margin:.3f}"
    )
    print("  hardest variation case:")
    print(
        f"    {hardest_variation.case_id}: "
        f"pred={hardest_variation.predicted_token}, correct={hardest_variation.correct_token}, "
        f"foil={hardest_variation.foil_token}, margin={hardest_variation.margin:.3f}"
    )
    print()

    payload = {
        "experiment_name": experiment_name,
        "question": QUESTION,
        "hypothesis": HYPOTHESIS,
        "changed_variable": CHANGED_VARIABLE,
        "baseline": BASELINE_DESC,
        "variation": VARIATION_DESC,
        "mode": "family_a_suite",
        "suite": {
            "name": suite.name,
            "description": suite.description,
            "protocol": (
                "one shared model per condition on a shared Family A train split, "
                "checkpoint selected by validation loss, evaluated on held-out "
                "test-template cases built from seen tokens"
            ),
            "model_config": {
                "d_model": RESEARCH_BASE_CONFIG.d_model,
                "num_heads": RESEARCH_BASE_CONFIG.num_heads,
                "num_layers": RESEARCH_BASE_CONFIG.num_layers,
                "max_seq_len": RESEARCH_BASE_CONFIG.max_seq_len,
                "use_positional_embeddings": RESEARCH_BASE_CONFIG.use_positional_embeddings,
            },
            "num_task_instances": len(suite.task_ids),
            "num_training_sentences": len(suite.train_corpus_tokens) // 8,
            "num_validation_sentences": len(suite.val_corpus_tokens) // 8,
            "num_test_sentences": len(suite.test_corpus_tokens) // 8,
            "num_eval_cases": len(suite.eval_cases),
            "task_ids": suite.task_ids,
            "train_templates": [asdict(template) for template in suite.train_templates],
            "val_templates": [asdict(template) for template in suite.val_templates],
            "test_templates": [asdict(template) for template in suite.test_templates],
        },
        "results": {
            "baseline": {
                "label": baseline.label,
                "seq_len": baseline.seq_len,
                "num_train_examples": baseline.num_train_examples,
                "num_val_examples": baseline.num_val_examples,
                "loss_log": baseline.loss_log,
                "val_loss_log": baseline.val_loss_log,
                "best_epoch": baseline.best_epoch,
                "aggregate": asdict(baseline.aggregate),
                "per_task_summary": baseline_task_summary,
                "case_results": [asdict(case) for case in baseline.case_results],
            },
            "variation": {
                "label": variation.label,
                "seq_len": variation.seq_len,
                "num_train_examples": variation.num_train_examples,
                "num_val_examples": variation.num_val_examples,
                "loss_log": variation.loss_log,
                "val_loss_log": variation.val_loss_log,
                "best_epoch": variation.best_epoch,
                "aggregate": asdict(variation.aggregate),
                "per_task_summary": variation_task_summary,
                "case_results": [asdict(case) for case in variation.case_results],
            },
        },
    }
    output_path = save_json_payload(
        results_dir=RESULTS_DIR,
        experiment_name=experiment_name,
        payload=payload,
    )
    print("STEP 8: SAVED RESULT")
    print(f"  saved_json = {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the context-length baseline experiment in single-corpus or suite mode."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "suite"),
        default="suite",
        help="single reproduces the original hand-written corpus; suite runs Family A.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for model initialization and training order.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "single":
        run_single_mode(seed=args.seed)
    else:
        run_suite_mode(seed=args.seed)


if __name__ == "__main__":
    main()
