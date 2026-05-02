from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ladder = load_json(RESULTS_DIR / "family_b_context_visibility_ladder_probe_stage1.json")
    head_grid = load_json(RESULTS_DIR / "family_b_head_visibility_grid_probe_stage1.json")
    depth_grid = load_json(RESULTS_DIR / "family_b_depth_visibility_grid_probe_stage1.json")
    shortcut = load_json(RESULTS_DIR / "family_b_single_clue_shortcut_diagnostic_stage1.json")

    vis_summary = ladder["summary"]
    head_summary = head_grid["summary"]
    depth_summary = depth_grid["summary"]
    shortcut_summary = shortcut["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: visibility ladder
    labels = ["0 clues", "1 clue", "2 clues"]
    means = [
        vis_summary["no_clue_visible"]["accuracy"]["mean"],
        vis_summary["one_clue_visible"]["accuracy"]["mean"],
        vis_summary["two_clues_visible"]["accuracy"]["mean"],
    ]
    stds = [
        vis_summary["no_clue_visible"]["accuracy"]["std"],
        vis_summary["one_clue_visible"]["accuracy"]["std"],
        vis_summary["two_clues_visible"]["accuracy"]["std"],
    ]
    axes[0].bar(labels, means, yerr=stds, capsize=4, color=["#d9d9d9", "#9ecae1", "#3182bd"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Family B Stage 1 Visibility Ladder")
    axes[0].set_ylabel("Held-out accuracy")

    # Panel 2: head/depth under each visibility regime
    x = [0, 1, 2]
    width = 0.18
    axes[1].bar(
        [v - 1.5 * width for v in x],
        [
            head_summary["seq_len_2"]["baseline_accuracy"]["mean"],
            head_summary["seq_len_4"]["baseline_accuracy"]["mean"],
            head_summary["seq_len_5"]["baseline_accuracy"]["mean"],
        ],
        width,
        label="1 head",
        color="#fdd0a2",
    )
    axes[1].bar(
        [v - 0.5 * width for v in x],
        [
            head_summary["seq_len_2"]["variation_accuracy"]["mean"],
            head_summary["seq_len_4"]["variation_accuracy"]["mean"],
            head_summary["seq_len_5"]["variation_accuracy"]["mean"],
        ],
        width,
        label="2 heads",
        color="#fd8d3c",
    )
    axes[1].bar(
        [v + 0.5 * width for v in x],
        [
            depth_summary["seq_len_2"]["baseline_accuracy"]["mean"],
            depth_summary["seq_len_4"]["baseline_accuracy"]["mean"],
            depth_summary["seq_len_5"]["baseline_accuracy"]["mean"],
        ],
        width,
        label="1 layer",
        color="#c7e9c0",
    )
    axes[1].bar(
        [v + 1.5 * width for v in x],
        [
            depth_summary["seq_len_2"]["variation_accuracy"]["mean"],
            depth_summary["seq_len_4"]["variation_accuracy"]["mean"],
            depth_summary["seq_len_5"]["variation_accuracy"]["mean"],
        ],
        width,
        label="2 layers",
        color="#31a354",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Architecture Effects Depend on Visibility")
    axes[1].legend(frameon=False, fontsize=8)

    # Panel 3: shortcut diagnostic
    shortcut_labels = ["Shortcut failure", "Correct separation"]
    one_means = [
        shortcut_summary["one_clue_visible"]["shortcut_failure_rate"]["mean"],
        shortcut_summary["one_clue_visible"]["correct_separation_rate"]["mean"],
    ]
    two_means = [
        shortcut_summary["two_clues_visible"]["shortcut_failure_rate"]["mean"],
        shortcut_summary["two_clues_visible"]["correct_separation_rate"]["mean"],
    ]
    axes[2].bar([0 - width / 2, 1 - width / 2], one_means, width, label="1 clue visible", color="#9ecae1")
    axes[2].bar([0 + width / 2, 1 + width / 2], two_means, width, label="2 clues visible", color="#3182bd")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(shortcut_labels)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Shortcut Regime vs Composition Regime")
    axes[2].legend(frameon=False, fontsize=8)

    fig.suptitle("Family B Stage 1 Main Result: Visibility Gates Composition", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path = RESULTS_DIR / "family_b_main_figure.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(out_path)


if __name__ == "__main__":
    main()
