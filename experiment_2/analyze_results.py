import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "checkpoints" / "ablation" / "ablation_results.json"
FIGURE_PATH = PROJECT_ROOT / "checkpoints" / "ablation" / "ablation_results.png"


def load_results(results_path=RESULTS_PATH):
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_results(payload):
    if isinstance(payload, list):
        return [
            {
                "ablation_type": item["ablation_type"],
                "num_seeds": 1,
                "val_loss_mean": item["val_loss"],
                "val_loss_std": 0.0,
                "val_mae_mean": item["val_mae"],
                "val_mae_std": 0.0,
                "val_rmse_mean": item.get("val_rmse", math.sqrt(item["val_mse"])),
                "val_rmse_std": 0.0,
                "val_r2_mean": item.get("val_r2", float("nan")),
                "val_r2_std": 0.0,
                "test_loss_mean": item["test_loss"],
                "test_loss_std": 0.0,
                "test_mae_mean": item["test_mae"],
                "test_mae_std": 0.0,
                "test_rmse_mean": item.get("test_rmse", math.sqrt(item["test_mse"])),
                "test_rmse_std": 0.0,
                "test_r2_mean": item.get("test_r2", float("nan")),
                "test_r2_std": 0.0,
            }
            for item in payload
        ]

    normalized_summary = []
    for item in payload["summary"]:
        normalized_item = dict(item)
        normalized_item.setdefault("val_rmse_mean", math.sqrt(item["val_mse_mean"]))
        normalized_item.setdefault("val_rmse_std", 0.0)
        normalized_item.setdefault("val_r2_mean", float("nan"))
        normalized_item.setdefault("val_r2_std", 0.0)
        normalized_item.setdefault("test_rmse_mean", math.sqrt(item["test_mse_mean"]))
        normalized_item.setdefault("test_rmse_std", 0.0)
        normalized_item.setdefault("test_r2_mean", float("nan"))
        normalized_item.setdefault("test_r2_std", 0.0)
        normalized_summary.append(normalized_item)
    return normalized_summary


def analyze_results(summary):
    ablation_types = [item["ablation_type"] for item in summary]

    print("\n===== Feature Sequence Ablation Results: Mean +/- Std =====")
    print("{:<18} {:<7} {:<22} {:<22} {:<22} {:<22} {:<22} {:<22}".format(
        "Model", "Seeds", "Val Loss", "Val MAE", "Test Loss", "Test MAE", "Test RMSE", "Test R2"
    ))
    print("-" * 175)
    for item in summary:
        print("{:<18} {:<7} {:.6f} +/- {:.6f}   {:.6f} +/- {:.6f}   {:.6f} +/- {:.6f}   {:.6f} +/- {:.6f}   {:.6f} +/- {:.6f}   {:.6f} +/- {:.6f}".format(
            item["ablation_type"],
            item["num_seeds"],
            item["val_loss_mean"],
            item["val_loss_std"],
            item["val_mae_mean"],
            item["val_mae_std"],
            item["test_loss_mean"],
            item["test_loss_std"],
            item["test_mae_mean"],
            item["test_mae_std"],
            item["test_rmse_mean"],
            item["test_rmse_std"],
            item["test_r2_mean"],
            item["test_r2_std"],
        ))

    if "full" not in ablation_types:
        return

    full = next(item for item in summary if item["ablation_type"] == "full")
    full_val_mae = full["val_mae_mean"]
    full_test_mae = full["test_mae_mean"]

    print("\n===== Mean MAE Change Relative to Full =====")
    print("{:<15} {:<18} {:<18}".format(
        "Model", "Val MAE Change", "Test MAE Change"
    ))
    print("-" * 55)
    for item in summary:
        if item["ablation_type"] == "full":
            continue
        val_change = (item["val_mae_mean"] - full_val_mae) / full_val_mae * 100
        test_change = (item["test_mae_mean"] - full_test_mae) / full_test_mae * 100
        print("{:<15} {:+.2f}%             {:+.2f}%".format(
            item["ablation_type"], val_change, test_change
        ))


def plot_results(summary):
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    ablation_types = [item["ablation_type"] for item in summary]
    colors = plt.cm.tab10(np.arange(len(ablation_types)))
    x = np.arange(len(ablation_types))

    plots = [
        ("val_loss", "Validation SmoothL1 Loss", "Loss"),
        ("val_mae", "Validation MAE", "MAE"),
        ("test_loss", "Test SmoothL1 Loss", "Loss"),
        ("test_mae", "Test MAE", "MAE"),
        ("test_rmse", "Test RMSE", "RMSE"),
        ("test_r2", "Test R2", "R2"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 14))
    fig.suptitle("Feature Sequence Ablation Results", fontsize=16)

    for ax, (metric, title, ylabel) in zip(axes.reshape(-1), plots):
        means = [item[f"{metric}_mean"] for item in summary]
        stds = [item[f"{metric}_std"] for item in summary]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(ablation_types, rotation=45, ha="right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURE_PATH)
    print(f"\nResults plot saved to {FIGURE_PATH}")


def main():
    if not RESULTS_PATH.exists():
        print(f"Error: Results file not found at {RESULTS_PATH}")
        print("Please run experiment_2/train_ablation.py and experiment_2/test_ablation.py first.")
        return

    payload = load_results()
    summary = normalize_results(payload)
    analyze_results(summary)
    plot_results(summary)


if __name__ == "__main__":
    main()
