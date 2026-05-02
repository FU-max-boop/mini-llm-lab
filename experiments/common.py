from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ExperimentMetadata:
    experiment_name: str
    question: str
    hypothesis: str
    changed_variable: str
    baseline: str
    variation: str
    key_ambiguity: str


@dataclass
class FailureCase:
    setting: str
    prompt_suffix: list[str]
    why_it_fails: str


@dataclass
class ExperimentResult:
    label: str
    seq_len: int
    num_examples: int
    loss_log: list[tuple[int, float]]
    cat_top: list[tuple[str, float]]
    dog_top: list[tuple[str, float]]
    cat_gen: list[str]
    dog_gen: list[str]
    val_loss_log: list[tuple[int, float]] | None = None
    best_epoch: int | None = None
    num_val_examples: int = 0


def format_top(items: list[tuple[str, float]]) -> str:
    return ", ".join(f"{token} ({prob:.3f})" for token, prob in items)


def save_json_payload(*, results_dir: Path, experiment_name: str, payload: dict) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / f"{experiment_name}.json"
    output_path.write_text(json.dumps(payload, indent=2))
    return output_path


def save_pairwise_results(
    *,
    results_dir: Path,
    metadata: ExperimentMetadata,
    corpus_tokens: list[str],
    baseline: ExperimentResult,
    variation: ExperimentResult,
    failure_case: FailureCase,
) -> Path:
    payload = {
        "experiment_name": metadata.experiment_name,
        "question": metadata.question,
        "hypothesis": metadata.hypothesis,
        "changed_variable": metadata.changed_variable,
        "baseline": metadata.baseline,
        "variation": metadata.variation,
        "corpus_tokens": corpus_tokens,
        "key_ambiguity": metadata.key_ambiguity,
        "results": {
            "baseline": asdict(baseline),
            "variation": asdict(variation),
        },
        "failure_case": asdict(failure_case),
    }
    return save_json_payload(
        results_dir=results_dir,
        experiment_name=metadata.experiment_name,
        payload=payload,
    )
