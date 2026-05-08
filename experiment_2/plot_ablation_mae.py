import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "checkpoints" / "ablation" / "ablation_results.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "ablation" / "figures"

MODEL_LABELS = {
    "full": "Full",
    "no_text": "w/o Text",
    "no_image": "w/o Image",
    "no_num": "w/o Numeric",
    "no_self_attention": "w/o Self-Attn",
    "no_sequence_split": "w/o Sequence",
    "no_residual": "w/o Residual",
    "no_layernorm": "w/o LayerNorm",
}

MODEL_ORDER = [
    "full",
    "no_text",
    "no_image",
    "no_num",
    "no_self_attention",
    "no_sequence_split",
    "no_residual",
    "no_layernorm",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Plot paper-style MAE comparison for ablation models.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prefix", type=str, default="ablation_mae_comparison_paper")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--paper-style", action="store_true")
    return parser.parse_args()


def load_summary(path):
    if not path.exists():
        raise FileNotFoundError(f"Ablation results not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        return [
            {
                "ablation_type": item["ablation_type"],
                "val_mae_mean": item["val_mae"],
                "val_mae_std": 0.0,
                "test_mae_mean": item["test_mae"],
                "test_mae_std": 0.0,
            }
            for item in payload
        ]
    return payload["summary"]


def build_table(summary):
    rows = []
    by_name = {item["ablation_type"]: item for item in summary}
    full_test_mae = by_name["full"]["test_mae_mean"]

    ordered_names = [name for name in MODEL_ORDER if name in by_name]
    ordered_names.extend(name for name in by_name if name not in ordered_names)

    for name in ordered_names:
        item = by_name[name]
        test_mae = float(item["test_mae_mean"])
        val_mae = float(item["val_mae_mean"])
        rows.append(
            {
                "ablation_type": name,
                "model": MODEL_LABELS.get(name, name),
                "val_mae_mean": val_mae,
                "val_mae_std": float(item.get("val_mae_std", 0.0)),
                "test_mae_mean": test_mae,
                "test_mae_std": float(item.get("test_mae_std", 0.0)),
                "test_mae_delta": test_mae - full_test_mae,
                "test_mae_change_percent": (test_mae - full_test_mae) / full_test_mae * 100.0,
            }
        )
    return pd.DataFrame(rows)


def configure_style(paper_style):
    if not paper_style:
        return
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax):
    ax.grid(True, axis="x", color="#e8e8e8", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#4a4a4a")


def plot_mae(table, args):
    configure_style(args.paper_style)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_mae, ax_delta) = plt.subplots(
        1,
        2,
        figsize=(10.8, 5.4) if args.paper_style else (12.8, 6.2),
        dpi=args.dpi,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28},
    )

    y = np.arange(len(table))
    height = 0.34
    val_color = "#a65783"
    test_color = "#efaa7d"
    delta_color = "#7a2b73"
    full_color = "#bcbcbc"

    ax_mae.barh(
        y - height / 2,
        table["val_mae_mean"],
        xerr=table["val_mae_std"],
        height=height,
        color=val_color,
        alpha=0.88,
        label="Val MAE",
        capsize=3,
    )
    ax_mae.barh(
        y + height / 2,
        table["test_mae_mean"],
        xerr=table["test_mae_std"],
        height=height,
        color=test_color,
        alpha=0.95,
        label="Test MAE",
        capsize=3,
    )
    ax_mae.set_yticks(y)
    ax_mae.set_yticklabels(table["model"])
    ax_mae.invert_yaxis()
    ax_mae.set_xlabel("MAE")
    ax_mae.legend(frameon=False, loc="lower right")
    style_axis(ax_mae)

    xmax = max(float(table["val_mae_mean"].max()), float(table["test_mae_mean"].max()))
    ax_mae.set_xlim(0, xmax * 1.12)
    for idx, value in enumerate(table["test_mae_mean"]):
        ax_mae.text(value + xmax * 0.015, idx + height / 2, f"{value:.3f}", va="center", fontsize=8)

    colors = [full_color if name == "full" else delta_color for name in table["ablation_type"]]
    ax_delta.barh(y, table["test_mae_change_percent"], color=colors, alpha=0.9)
    ax_delta.axvline(0.0, color="#2f2f2f", linewidth=0.9)
    ax_delta.set_yticks(y)
    ax_delta.set_yticklabels([])
    ax_delta.invert_yaxis()
    ax_delta.set_xlabel("Test MAE increase (%)")
    style_axis(ax_delta)

    delta_max = float(table["test_mae_change_percent"].max())
    ax_delta.set_xlim(0, delta_max * 1.16 if delta_max > 0 else 1)
    for idx, value in enumerate(table["test_mae_change_percent"]):
        text = "baseline" if math.isclose(value, 0.0, abs_tol=1e-9) else f"+{value:.1f}%"
        ax_delta.text(max(value, 0) + max(delta_max, 1) * 0.02, idx, text, va="center", fontsize=8)

    if not args.paper_style:
        fig.suptitle("Ablation MAE Comparison", fontsize=14)

    png_path = args.output_dir / f"{args.prefix}.png"
    pdf_path = args.output_dir / f"{args.prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    args = parse_args()
    summary = load_summary(args.results)
    table = build_table(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.prefix}.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    png_path, pdf_path = plot_mae(table, args)

    print(f"Results: {args.results}")
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
