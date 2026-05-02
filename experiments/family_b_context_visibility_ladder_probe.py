from __future__ import annotations

import argparse
import statistics
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import save_json_payload
from experiments.family_b_prompt_selected_common import (
    build_suite,
    suite_metadata_payload,
    train_with_prompt_selection,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Family B three-level context visibility ladder probe."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[27, 37, 467, 1167, 1187])
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--scale", type=str, default="base")
    return parser.parse_args()


def metric_summary(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "values": []}
    mean_value = statistics.fmean(values)
    std_value = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean_value, "std": std_value, "values": values}


def summarize(per_seed_results: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for label in ("no_clue_visible", "one_clue_visible", "two_clues_visible"):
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

    def delta(metric_label: str, left: str, right: str) -> dict[str, dict]:
        values = [
            row[right]["aggregate"][metric_label] - row[left]["aggregate"][metric_label]
            for row in per_seed_results
        ]
        return {metric_label: metric_summary(values)}

    summary["delta_one_minus_none"] = delta("accuracy", "no_clue_visible", "one_clue_visible")
    summary["delta_two_minus_one"] = delta("accuracy", "one_clue_visible", "two_clues_visible")
    summary["delta_two_minus_none"] = delta("accuracy", "no_clue_visible", "two_clues_visible")
    return summary


def main() -> None:
    args = parse_args()
    suite = build_suite(scale=args.scale)
    per_seed_results = []

    for seed in args.seeds:
        no_clue_visible = train_with_prompt_selection(
            suite=suite,
            seq_len=2,
            num_heads=2,
            num_layers=2,
            seed=seed,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
        )
        one_clue_visible = train_with_prompt_selection(
            suite=suite,
            seq_len=4,
            num_heads=2,
            num_layers=2,
            seed=seed,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
        )
        two_clues_visible = train_with_prompt_selection(
            suite=suite,
            seq_len=5,
            num_heads=2,
            num_layers=2,
            seed=seed,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
        )
        per_seed_results.append(
            {
                "seed": seed,
                "no_clue_visible": no_clue_visible,
                "one_clue_visible": one_clue_visible,
                "two_clues_visible": two_clues_visible,
            }
        )

    payload = {
        "experiment_name": "family_b_context_visibility_ladder_probe",
        "question": (
            "On Family B, how does performance change as the visible prompt window covers "
            "zero clues, one clue, or both earlier clues?"
        ),
        "protocol": "held-out template split with validation prompt-accuracy checkpoint selection",
        "suite": suite_metadata_payload(suite),
        "visibility_levels": {
            "seq_len_2": {
                "label": "no_clue_visible",
                "interpretation": "Only the local suffix is visible; clue_a and clue_b are both outside the window.",
            },
            "seq_len_4": {
                "label": "one_clue_visible",
                "interpretation": "The later clue is visible, but clue_a is still outside the window.",
            },
            "seq_len_5": {
                "label": "two_clues_visible",
                "interpretation": "Both clue_a and clue_b are visible together.",
            },
        },
        "config": {
            "scale": args.scale,
            "seeds": args.seeds,
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "learning_rate": args.learning_rate,
        },
        "per_seed_results": per_seed_results,
        "summary": summarize(per_seed_results),
    }
    output_path = save_json_payload(
        results_dir=RESULTS_DIR,
        experiment_name=(
            "family_b_context_visibility_ladder_probe"
            if args.scale == "base"
            else f"family_b_context_visibility_ladder_probe_{args.scale}"
        ),
        payload=payload,
    )
    print(f"saved_json = {output_path}")


if __name__ == "__main__":
    main()
