from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_PATH = RESULTS_DIR / "family_b_main_figure.png"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_summaries() -> tuple[dict, dict, dict, dict]:
    ladder = load_json(RESULTS_DIR / "family_b_context_visibility_ladder_probe_stage1.json")
    head_grid = load_json(RESULTS_DIR / "family_b_head_visibility_grid_probe_stage1.json")
    depth_grid = load_json(RESULTS_DIR / "family_b_depth_visibility_grid_probe_stage1.json")
    shortcut = load_json(RESULTS_DIR / "family_b_single_clue_shortcut_diagnostic_stage1.json")
    return ladder["summary"], head_grid["summary"], depth_grid["summary"], shortcut["summary"]


def render_with_matplotlib() -> None:
    import matplotlib.pyplot as plt

    vis_summary, head_summary, depth_summary, shortcut_summary = load_summaries()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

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
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")


def render_with_pillow() -> None:
    from PIL import Image, ImageDraw, ImageFont

    vis_summary, head_summary, depth_summary, shortcut_summary = load_summaries()
    image = Image.new("RGB", (1800, 720), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=32)
    panel_font = ImageFont.load_default(size=22)
    label_font = ImageFont.load_default(size=18)
    small_font = ImageFont.load_default(size=15)

    draw.text((48, 28), "Family B Stage 1 Main Result: Visibility Gates Composition", fill="#111111", font=title_font)

    def panel_box(x0: int, y0: int, w: int, h: int, title: str) -> tuple[int, int, int, int]:
        draw.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=8, outline="#d9d9d9", width=2, fill="#ffffff")
        draw.text((x0 + 20, y0 + 18), title, fill="#111111", font=panel_font)
        return x0 + 56, y0 + 82, x0 + w - 28, y0 + h - 72

    def draw_axes(left: int, top: int, right: int, bottom: int) -> None:
        draw.line((left, bottom, right, bottom), fill="#444444", width=2)
        draw.line((left, top, left, bottom), fill="#444444", width=2)
        for tick in [0, 0.25, 0.5, 0.75, 1.0]:
            y = bottom - int((bottom - top) * tick)
            draw.line((left - 5, y, left, y), fill="#444444", width=1)
            draw.text((left - 48, y - 8), f"{tick:.2f}".rstrip("0").rstrip("."), fill="#555555", font=small_font)

    def draw_bars(
        area: tuple[int, int, int, int],
        labels: list[str],
        series: list[tuple[str, list[float], str]],
        *,
        show_values: bool = True,
    ) -> None:
        left, top, right, bottom = area
        draw_axes(left, top, right, bottom)
        group_width = (right - left) / len(labels)
        bar_width = min(46, int(group_width / (len(series) + 1)))
        for gi, label in enumerate(labels):
            group_center = left + group_width * (gi + 0.5)
            for si, (_, values, color) in enumerate(series):
                value = values[gi]
                x0 = int(group_center - (len(series) * bar_width) / 2 + si * bar_width)
                x1 = x0 + bar_width - 5
                y0 = bottom - int((bottom - top) * max(0.0, min(1.0, value)))
                draw.rectangle((x0, y0, x1, bottom), fill=color)
                if show_values:
                    draw.text((x0 - 2, y0 - 22), f"{value:.3f}", fill="#222222", font=small_font)
            draw.text((int(group_center - 42), bottom + 14), label, fill="#333333", font=label_font)
        legend_x = left
        legend_y = bottom + 42
        for name, _, color in series:
            draw.rectangle((legend_x, legend_y, legend_x + 18, legend_y + 18), fill=color)
            draw.text((legend_x + 26, legend_y - 1), name, fill="#333333", font=small_font)
            legend_x += 145

    area1 = panel_box(40, 100, 540, 560, "Visibility ladder")
    draw_bars(
        area1,
        ["0 clues", "1 clue", "2 clues"],
        [
            (
                "accuracy",
                [
                    vis_summary["no_clue_visible"]["accuracy"]["mean"],
                    vis_summary["one_clue_visible"]["accuracy"]["mean"],
                    vis_summary["two_clues_visible"]["accuracy"]["mean"],
                ],
                "#3182bd",
            )
        ],
    )

    area2 = panel_box(630, 100, 540, 560, "Architecture effects")
    draw_bars(
        area2,
        ["0 clues", "1 clue", "2 clues"],
        [
            (
                "1 head",
                [
                    head_summary["seq_len_2"]["baseline_accuracy"]["mean"],
                    head_summary["seq_len_4"]["baseline_accuracy"]["mean"],
                    head_summary["seq_len_5"]["baseline_accuracy"]["mean"],
                ],
                "#fdd0a2",
            ),
            (
                "2 heads",
                [
                    head_summary["seq_len_2"]["variation_accuracy"]["mean"],
                    head_summary["seq_len_4"]["variation_accuracy"]["mean"],
                    head_summary["seq_len_5"]["variation_accuracy"]["mean"],
                ],
                "#fd8d3c",
            ),
            (
                "1 layer",
                [
                    depth_summary["seq_len_2"]["baseline_accuracy"]["mean"],
                    depth_summary["seq_len_4"]["baseline_accuracy"]["mean"],
                    depth_summary["seq_len_5"]["baseline_accuracy"]["mean"],
                ],
                "#c7e9c0",
            ),
            (
                "2 layers",
                [
                    depth_summary["seq_len_2"]["variation_accuracy"]["mean"],
                    depth_summary["seq_len_4"]["variation_accuracy"]["mean"],
                    depth_summary["seq_len_5"]["variation_accuracy"]["mean"],
                ],
                "#31a354",
            ),
        ],
        show_values=False,
    )

    area3 = panel_box(1220, 100, 540, 560, "Shortcut diagnostic")
    draw_bars(
        area3,
        ["shortcut fail", "correct sep"],
        [
            (
                "1 clue",
                [
                    shortcut_summary["one_clue_visible"]["shortcut_failure_rate"]["mean"],
                    shortcut_summary["one_clue_visible"]["correct_separation_rate"]["mean"],
                ],
                "#9ecae1",
            ),
            (
                "2 clues",
                [
                    shortcut_summary["two_clues_visible"]["shortcut_failure_rate"]["mean"],
                    shortcut_summary["two_clues_visible"]["correct_separation_rate"]["mean"],
                ],
                "#3182bd",
            ),
        ],
    )
    image.save(OUT_PATH)


def main() -> None:
    try:
        render_with_matplotlib()
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        render_with_pillow()
    print(OUT_PATH)


if __name__ == "__main__":
    main()
