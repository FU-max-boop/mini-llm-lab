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


VISIBILITY_LEVELS = {
    "seq_len_2": {"seq_len": 2, "label": "no_clue_visible"},
    "seq_len_4": {"seq_len": 4, "label": "one_clue_visible"},
    "seq_len_5": {"seq_len": 5, "label": "two_clues_visible"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Family B depth ablations across the 2/4/5 visibility ladder."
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


def summarize(per_seed_results: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for key in VISIBILITY_LEVELS:
        baseline_acc = [row[key]["baseline"]["aggregate"]["accuracy"] for row in per_seed_results]
        variation_acc = [row[key]["variation"]["aggregate"]["accuracy"] for row in per_seed_results]
        delta_acc = [
            row[key]["variation"]["aggregate"]["accuracy"]
            - row[key]["baseline"]["aggregate"]["accuracy"]
            for row in per_seed_results
        ]
        summary[key] = {
            "baseline_accuracy": metric_summary(baseline_acc),
            "variation_accuracy": metric_summary(variation_acc),
            "delta_accuracy": metric_summary(delta_acc),
        }
    return summary


def main() -> None:
    args = parse_args()
    suite = build_suite(scale=args.scale)
    per_seed_results = []
    for seed in args.seeds:
        row = {"seed": seed}
        for key, cfg in VISIBILITY_LEVELS.items():
            baseline = train_with_prompt_selection(
                suite=suite,
                seq_len=cfg["seq_len"],
                num_heads=2,
                num_layers=1,
                seed=seed,
                max_epochs=args.max_epochs,
                min_epochs=args.min_epochs,
                patience=args.patience,
                learning_rate=args.learning_rate,
            )
            variation = train_with_prompt_selection(
                suite=suite,
                seq_len=cfg["seq_len"],
                num_heads=2,
                num_layers=2,
                seed=seed,
                max_epochs=args.max_epochs,
                min_epochs=args.min_epochs,
                patience=args.patience,
                learning_rate=args.learning_rate,
            )
            row[key] = {"baseline": baseline, "variation": variation}
        per_seed_results.append(row)

    payload = {
        "experiment_name": "family_b_depth_visibility_grid_probe",
        "question": "How does the depth effect change as Family B moves from zero visible clues to one visible clue to two visible clues?",
        "protocol": "held-out template split with validation prompt-accuracy checkpoint selection",
        "suite": suite_metadata_payload(suite),
        "visibility_levels": VISIBILITY_LEVELS,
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
            "family_b_depth_visibility_grid_probe"
            if args.scale == "base"
            else f"family_b_depth_visibility_grid_probe_{args.scale}"
        ),
        payload=payload,
    )
    print(f"saved_json = {output_path}")


if __name__ == "__main__":
    main()
