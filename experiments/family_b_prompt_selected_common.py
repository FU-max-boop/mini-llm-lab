from __future__ import annotations

from dataclasses import asdict
import statistics

import torch
import torch.nn as nn

import context_length_baseline as clb
from datasets.family_b import FamilyBEvalCase, FamilyBSuite, build_family_b_suite
from experiments.common import ExperimentResult
from models import ModernTinyTransformerConfig, ModernTinyTransformerLM, TinyTransformerLM


BRIDGE_BACKBONE_CONFIG = ModernTinyTransformerConfig(
    vocab_size=0,
    d_model=32,
    num_heads=2,
    num_layers=2,
    max_seq_len=8,
    mlp_ratio=4,
)

BRIDGE_V2_BACKBONE_CONFIG = ModernTinyTransformerConfig(
    vocab_size=0,
    d_model=48,
    num_heads=4,
    num_layers=3,
    max_seq_len=8,
    mlp_ratio=4,
)


def backbone_config_for_variant(
    *,
    model_variant: str,
    vocab_size: int,
    classic_num_heads: int,
    classic_num_layers: int,
    seq_len: int,
) -> tuple[str, dict]:
    if model_variant == "classic":
        config = {
            "vocab_size": vocab_size,
            "d_model": clb.RESEARCH_BASE_CONFIG.d_model,
            "num_heads": classic_num_heads,
            "num_layers": classic_num_layers,
            "max_seq_len": max(clb.RESEARCH_BASE_CONFIG.max_seq_len, seq_len),
            "use_positional_embeddings": clb.RESEARCH_BASE_CONFIG.use_positional_embeddings,
            "mlp_ratio": clb.RESEARCH_BASE_CONFIG.mlp_ratio,
        }
        return "classic", config

    if model_variant == "modern_bridge":
        config = {
            "vocab_size": vocab_size,
            "d_model": BRIDGE_BACKBONE_CONFIG.d_model,
            "num_heads": BRIDGE_BACKBONE_CONFIG.num_heads,
            "num_layers": BRIDGE_BACKBONE_CONFIG.num_layers,
            "max_seq_len": max(BRIDGE_BACKBONE_CONFIG.max_seq_len, seq_len),
            "mlp_ratio": BRIDGE_BACKBONE_CONFIG.mlp_ratio,
        }
        return "modern", config

    if model_variant == "modern_bridge_v2":
        config = {
            "vocab_size": vocab_size,
            "d_model": BRIDGE_V2_BACKBONE_CONFIG.d_model,
            "num_heads": BRIDGE_V2_BACKBONE_CONFIG.num_heads,
            "num_layers": BRIDGE_V2_BACKBONE_CONFIG.num_layers,
            "max_seq_len": max(BRIDGE_V2_BACKBONE_CONFIG.max_seq_len, seq_len),
            "mlp_ratio": BRIDGE_V2_BACKBONE_CONFIG.mlp_ratio,
        }
        return "modern", config

    raise ValueError(f"unknown model_variant: {model_variant}")


def metric_summary(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "values": []}
    mean_value = statistics.fmean(values)
    std_value = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean_value, "std": std_value, "values": values}


def build_validation_eval_cases(suite: FamilyBSuite) -> list[FamilyBEvalCase]:
    val_cases: list[FamilyBEvalCase] = []
    for task_id in suite.task_ids:
        task_test_cases = [case for case in suite.eval_cases if case.task_id == task_id]
        candidate_tokens = task_test_cases[0].candidate_tokens
        task_clue_target_rows = [
            (case.clue_a_token, case.clue_b_token, case.target_token)
            for case in task_test_cases[:4]
        ]
        seen = set()
        deduped_rows = []
        for row in task_clue_target_rows:
            if row not in seen:
                seen.add(row)
                deduped_rows.append(row)
        for template in suite.val_templates:
            for clue_a, clue_b, target in deduped_rows:
                val_cases.append(
                    FamilyBEvalCase(
                        task_id=task_id,
                        template_id=template.template_id,
                        case_id=f"{template.template_id}:{clue_a}_{clue_b}_to_{target}",
                        clue_a_token=clue_a,
                        clue_b_token=clue_b,
                        target_token=target,
                        candidate_tokens=candidate_tokens,
                        prompt_tokens=[
                            "<bos>",
                            "the",
                            clue_a,
                            clue_b,
                            template.verb_token,
                            template.prep_token,
                            template.article_token,
                        ],
                    )
                )
    return val_cases


def evaluate_cases(
    *,
    model: TinyTransformerLM,
    seq_len: int,
    eval_cases: list[FamilyBEvalCase],
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
) -> clb.SuiteExperimentResult:
    probe_result = ExperimentResult(
        label="probe",
        seq_len=seq_len,
        num_examples=0,
        loss_log=[],
        cat_top=[],
        dog_top=[],
        cat_gen=[],
        dog_gen=[],
        val_loss_log=[],
        best_epoch=None,
        num_val_examples=0,
    )
    case_results: list[clb.SuiteCaseResult] = []
    for case in eval_cases:
        base_case = clb.evaluate_suite_case(
            model=model,
            case_prompt_tokens=case.prompt_tokens,
            correct_token=case.target_token,
            candidate_tokens=case.candidate_tokens,
            seq_len=seq_len,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
        )
        case_results.append(
            clb.SuiteCaseResult(
                case_id=f"{case.task_id}:{case.case_id}",
                clue_token=f"{case.clue_a_token}/{case.clue_b_token}",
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
    aggregate = clb.SuiteAggregate(
        accuracy=sum(1 for case in case_results if case.is_correct) / num_cases,
        avg_correct_prob=sum(case.correct_prob for case in case_results) / num_cases,
        avg_margin=sum(case.margin for case in case_results) / num_cases,
        num_cases=num_cases,
        num_failures=sum(1 for case in case_results if not case.is_correct),
    )
    return clb.SuiteExperimentResult(
        label=probe_result.label,
        seq_len=probe_result.seq_len,
        num_train_examples=0,
        num_val_examples=0,
        loss_log=[],
        val_loss_log=[],
        best_epoch=None,
        aggregate=aggregate,
        case_results=case_results,
    )


def case_result_payload(case_result: clb.SuiteCaseResult) -> dict:
    task_id, template_id, _ = case_result.case_id.split(":", 2)
    payload = asdict(case_result)
    payload["task_id"] = task_id
    payload["template_id"] = template_id
    clue_a_token, clue_b_token = case_result.clue_token.split("/", 1)
    payload["clue_a_token"] = clue_a_token
    payload["clue_b_token"] = clue_b_token
    return payload


def aggregate_case_payloads(case_payloads: list[dict]) -> dict[str, dict]:
    def summarize_group(items: list[dict]) -> dict:
        num_cases = len(items)
        num_correct = sum(1 for item in items if item["is_correct"])
        prediction_histogram: dict[str, int] = {}
        for item in items:
            prediction_histogram[item["predicted_token"]] = (
                prediction_histogram.get(item["predicted_token"], 0) + 1
            )
        top_predictions = sorted(
            prediction_histogram.items(), key=lambda pair: (-pair[1], pair[0])
        )[:3]
        return {
            "accuracy": num_correct / num_cases,
            "avg_correct_prob": sum(item["correct_prob"] for item in items) / num_cases,
            "avg_margin": sum(item["margin"] for item in items) / num_cases,
            "num_cases": num_cases,
            "num_failures": num_cases - num_correct,
            "top_predictions": [
                {"token": token, "count": count} for token, count in top_predictions
            ],
        }

    task_groups: dict[str, list[dict]] = {}
    template_groups: dict[str, list[dict]] = {}
    for item in case_payloads:
        task_groups.setdefault(item["task_id"], []).append(item)
        template_groups.setdefault(item["template_id"], []).append(item)

    return {
        "task_summary": {
            task_id: summarize_group(items)
            for task_id, items in sorted(task_groups.items())
        },
        "template_summary": {
            template_id: summarize_group(items)
            for template_id, items in sorted(template_groups.items())
        },
    }


def train_with_prompt_selection(
    *,
    suite: FamilyBSuite,
    seq_len: int,
    num_heads: int,
    num_layers: int,
    seed: int,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    learning_rate: float,
    model_variant: str = "classic",
    include_case_results: bool = False,
) -> dict:
    token_to_id, id_to_token = clb.build_vocab(suite.vocab_tokens)
    train_corpus_ids = clb.encode(suite.train_corpus_tokens, token_to_id)
    val_eval_cases = build_validation_eval_cases(suite)

    shuffle_generator = torch.Generator().manual_seed(seed)
    train_loader, num_train_examples = clb.build_dataloader(
        train_corpus_ids,
        seq_len,
        batch_size=clb.HELDOUT_BATCH_SIZE,
        shuffle=True,
        generator=shuffle_generator,
    )

    torch.manual_seed(seed)
    model_family, model_config = backbone_config_for_variant(
        model_variant=model_variant,
        vocab_size=len(suite.vocab_tokens),
        classic_num_heads=num_heads,
        classic_num_layers=num_layers,
        seq_len=seq_len,
    )
    if model_family == "classic":
        model = TinyTransformerLM(**model_config)
    else:
        model = ModernTinyTransformerLM(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_epoch = None
    best_prompt_accuracy = float("-inf")
    best_state_dict = None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        model.train()
        for train_x, train_y in train_loader:
            optimizer.zero_grad()
            _, _, _, logits = model(train_x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, len(suite.vocab_tokens)), train_y.reshape(-1)
            )
            loss.backward()
            optimizer.step()

        val_prompt_result = evaluate_cases(
            model=model,
            seq_len=seq_len,
            eval_cases=val_eval_cases,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
        )
        val_prompt_accuracy = val_prompt_result.aggregate.accuracy

        if val_prompt_accuracy > best_prompt_accuracy:
            best_prompt_accuracy = val_prompt_accuracy
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            best_state_dict = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        if (epoch + 1) >= min_epochs and epochs_without_improvement >= patience:
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    result_seed = ExperimentResult(
        label="probe",
        seq_len=seq_len,
        num_examples=num_train_examples,
        loss_log=[],
        cat_top=[],
        dog_top=[],
        cat_gen=[],
        dog_gen=[],
        val_loss_log=[],
        best_epoch=best_epoch,
        num_val_examples=len(val_eval_cases),
    )
    test_result = evaluate_cases(
        model=model,
        seq_len=seq_len,
        eval_cases=suite.eval_cases,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )
    result = {
        "model_variant": model_variant,
        "model_config": model_config,
        "best_epoch": best_epoch,
        "best_val_prompt_accuracy": best_prompt_accuracy,
        "aggregate": asdict(test_result.aggregate),
    }
    if include_case_results:
        case_payloads = [case_result_payload(item) for item in test_result.case_results]
        result["case_results"] = case_payloads
        result.update(aggregate_case_payloads(case_payloads))
    return result


def summarize(per_seed_results: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for label in ("baseline", "variation"):
        accuracy_values = [row[label]["aggregate"]["accuracy"] for row in per_seed_results]
        margin_values = [row[label]["aggregate"]["avg_margin"] for row in per_seed_results]
        best_epoch_values = [float(row[label]["best_epoch"] or 0) for row in per_seed_results]
        val_prompt_values = [row[label]["best_val_prompt_accuracy"] for row in per_seed_results]
        summary[label] = {
            "accuracy": metric_summary(accuracy_values),
            "avg_margin": metric_summary(margin_values),
            "best_epoch": metric_summary(best_epoch_values),
            "best_val_prompt_accuracy": metric_summary(val_prompt_values),
        }
    delta_accuracy_values = [
        row["variation"]["aggregate"]["accuracy"] - row["baseline"]["aggregate"]["accuracy"]
        for row in per_seed_results
    ]
    summary["delta"] = {"accuracy": metric_summary(delta_accuracy_values)}
    return summary


def suite_metadata_payload(suite: FamilyBSuite) -> dict:
    sentence_len = 9
    return {
        "name": suite.name,
        "description": suite.description,
        "num_task_instances": len(suite.task_ids),
        "num_training_sentences": len(suite.train_corpus_tokens) // sentence_len,
        "num_validation_sentences": len(suite.val_corpus_tokens) // sentence_len,
        "num_test_sentences": len(suite.test_corpus_tokens) // sentence_len,
        "num_eval_cases": len(suite.eval_cases),
    }


def build_suite(*, scale: str = "base") -> FamilyBSuite:
    return build_family_b_suite(
        train_repeats_per_template=3,
        val_repeats=2,
        test_repeats=2,
        scale=scale,
    )
