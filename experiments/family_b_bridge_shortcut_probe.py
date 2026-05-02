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
from experiments.family_b_single_clue_shortcut_diagnostic import shortcut_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare classic and modern-bridge backbones on Family B shortcut behavior."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[27, 37, 467, 1167, 1187])
    parser.add_argument("--variants", nargs="+", default=["classic", "modern_bridge"])
    parser.add_argument("--scale", type=str, default="stage1")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument(
        "--output-stem",
        type=str,
        default="family_b_bridge_shortcut_probe",
        help="Result filename stem written under results/.",
    )
    return parser.parse_args()


def metric_summary(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "values": []}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


def summarize(results_by_variant: dict[str, list[dict]]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for variant, per_seed_results in results_by_variant.items():
        variant_summary: dict[str, dict] = {}
        for label in ("one_clue_visible", "two_clues_visible"):
            accuracy_values = [row[label]["aggregate"]["accuracy"] for row in per_seed_results]
            shortcut_failure_values = [row[label]["shortcut_metrics"]["shortcut_failure_rate"] for row in per_seed_results]
            separation_values = [row[label]["shortcut_metrics"]["correct_separation_rate"] for row in per_seed_results]
            variant_summary[label] = {
                "accuracy": metric_summary(accuracy_values),
                "shortcut_failure_rate": metric_summary(shortcut_failure_values),
                "correct_separation_rate": metric_summary(separation_values),
            }
        variant_summary["delta"] = {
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
        summary[variant] = variant_summary
    return summary


def main() -> None:
    args = parse_args()
    suite = build_suite(scale=args.scale)
    results_by_variant: dict[str, list[dict]] = {}

    for variant in args.variants:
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
                model_variant=variant,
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
                model_variant=variant,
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
        results_by_variant[variant] = per_seed_results

    payload = {
        "experiment_name": args.output_stem,
        "question": (
            "Does the single-clue shortcut regime and its breakdown at two visible clues "
            "survive under a more LLM-like tiny bridge backbone?"
        ),
        "protocol": "held-out template split with prompt-aligned checkpoint selection",
        "config": {
            "variants": args.variants,
            "scale": args.scale,
            "seeds": args.seeds,
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "learning_rate": args.learning_rate,
        },
        "results_by_variant": results_by_variant,
        "summary": summarize(results_by_variant),
    }
    output_path = save_json_payload(
        results_dir=RESULTS_DIR,
        experiment_name=args.output_stem,
        payload=payload,
    )
    print(f"saved_json = {output_path}")


if __name__ == "__main__":
    main()
