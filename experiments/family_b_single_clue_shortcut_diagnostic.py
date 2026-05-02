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
from experiments.family_b_prompt_selected_common import build_suite, train_with_prompt_selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose single-clue shortcut behavior on Family B."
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
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


def shortcut_metrics(case_results: list[dict]) -> dict:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in case_results:
        key = (row["task_id"], row["template_id"], row["clue_b_token"])
        groups.setdefault(key, []).append(row)

    collapse_flags = []
    shortcut_failure_flags = []
    correct_separation_flags = []
    examples = []

    for (task_id, template_id, clue_b_token), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["clue_a_token"])
        predicted_tokens = {row["predicted_token"] for row in rows}
        same_prediction = len(predicted_tokens) == 1
        both_correct = all(row["is_correct"] for row in rows)
        correct_separation = len(predicted_tokens) == len(rows) and both_correct

        collapse_flags.append(1.0 if same_prediction else 0.0)
        shortcut_failure_flags.append(1.0 if same_prediction and not both_correct else 0.0)
        correct_separation_flags.append(1.0 if correct_separation else 0.0)

        if same_prediction and not both_correct and len(examples) < 8:
            examples.append(
                {
                    "task_id": task_id,
                    "template_id": template_id,
                    "visible_clue_b": clue_b_token,
                    "hidden_clue_a_values": [row["clue_a_token"] for row in rows],
                    "predicted_token": rows[0]["predicted_token"],
                    "correct_targets": [row["correct_token"] for row in rows],
                }
            )

    return {
        "num_groups": len(groups),
        "prediction_collapse_rate": sum(collapse_flags) / max(len(collapse_flags), 1),
        "shortcut_failure_rate": sum(shortcut_failure_flags) / max(len(shortcut_failure_flags), 1),
        "correct_separation_rate": sum(correct_separation_flags) / max(len(correct_separation_flags), 1),
        "example_shortcuts": examples,
    }


def summarize(per_seed_results: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for label in ("one_clue_visible", "two_clues_visible"):
        accuracy_values = [row[label]["aggregate"]["accuracy"] for row in per_seed_results]
        collapse_values = [row[label]["shortcut_metrics"]["prediction_collapse_rate"] for row in per_seed_results]
        shortcut_failure_values = [row[label]["shortcut_metrics"]["shortcut_failure_rate"] for row in per_seed_results]
        correct_separation_values = [row[label]["shortcut_metrics"]["correct_separation_rate"] for row in per_seed_results]
        summary[label] = {
            "accuracy": metric_summary(accuracy_values),
            "prediction_collapse_rate": metric_summary(collapse_values),
            "shortcut_failure_rate": metric_summary(shortcut_failure_values),
            "correct_separation_rate": metric_summary(correct_separation_values),
        }

    summary["delta"] = {
        "accuracy": metric_summary(
            [
                row["two_clues_visible"]["aggregate"]["accuracy"]
                - row["one_clue_visible"]["aggregate"]["accuracy"]
                for row in per_seed_results
            ]
        ),
        "shortcut_failure_rate": metric_summary(
            [
                row["two_clues_visible"]["shortcut_metrics"]["shortcut_failure_rate"]
                - row["one_clue_visible"]["shortcut_metrics"]["shortcut_failure_rate"]
                for row in per_seed_results
            ]
        ),
        "correct_separation_rate": metric_summary(
            [
                row["two_clues_visible"]["shortcut_metrics"]["correct_separation_rate"]
                - row["one_clue_visible"]["shortcut_metrics"]["correct_separation_rate"]
                for row in per_seed_results
            ]
        ),
    }
    return summary


def main() -> None:
    args = parse_args()
    suite = build_suite(scale=args.scale)
    per_seed_results = []

    for seed in args.seeds:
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
            include_case_results=True,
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
            include_case_results=True,
        )
        one_clue_visible["shortcut_metrics"] = shortcut_metrics(one_clue_visible["case_results"])
        two_clues_visible["shortcut_metrics"] = shortcut_metrics(two_clues_visible["case_results"])
        per_seed_results.append(
            {
                "seed": seed,
                "one_clue_visible": one_clue_visible,
                "two_clues_visible": two_clues_visible,
            }
        )

    payload = {
        "experiment_name": "family_b_single_clue_shortcut_diagnostic",
        "question": (
            "When only clue_b is visible on Family B, does the model collapse onto a visible-clue shortcut, "
            "and does that collapse reduce once both clues are visible?"
        ),
        "protocol": "held-out template split with validation prompt-accuracy checkpoint selection",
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
            "family_b_single_clue_shortcut_diagnostic"
            if args.scale == "base"
            else f"family_b_single_clue_shortcut_diagnostic_{args.scale}"
        ),
        payload=payload,
    )
    print(f"saved_json = {output_path}")


if __name__ == "__main__":
    main()
