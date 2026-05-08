import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_1.methods import (
    PAPER_TABLE_CSV,
    PAPER_TABLE_MD,
    SUMMARY_CSV,
    SUMMARY_JSON,
    TEST_RESULTS_PATH,
    save_csv_with_fallback,
)


def load_summary():
    if SUMMARY_JSON.exists():
        with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
            return json.load(f)["summary"]
    if TEST_RESULTS_PATH.exists():
        with open(TEST_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)["summary"]
    raise FileNotFoundError(
        f"Results not found. Run experiment_1/test_representative_methods.py first."
    )


def fmt_metric(item, metric):
    mean_key = f"{metric}_mean"
    std_key = f"{metric}_std"
    if mean_key not in item:
        return ""
    return f"{item[mean_key]:.6f} +/- {item.get(std_key, 0.0):.6f}"


def build_paper_table(summary):
    df = pd.DataFrame(summary)
    if df.empty:
        return df

    def col(name):
        if name in df:
            return df[name]
        return pd.Series([pd.NA] * len(df))

    table = pd.DataFrame(
        {
            "rank_by_test_mae": range(1, len(df) + 1),
            "method": df["method"],
            "family": df["family"],
            "num_seeds": df["num_seeds"],
            "seeds": df["seeds"],
            "val_mae_mean": col("val_mae_mean"),
            "val_mae_std": col("val_mae_std"),
            "test_mae_mean": col("test_mae_mean"),
            "test_mae_std": col("test_mae_std"),
            "test_rmse_mean": col("test_rmse_mean"),
            "test_rmse_std": col("test_rmse_std"),
            "test_r2_mean": col("test_r2_mean"),
            "test_r2_std": col("test_r2_std"),
            "best_epoch_mean": col("best_epoch_mean"),
        }
    )
    table = table.sort_values("test_mae_mean", na_position="last").reset_index(drop=True)
    table["rank_by_test_mae"] = range(1, len(table) + 1)
    return table


def write_markdown_table(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    summary = load_summary()
    print("\n===== Experiment 1 Representative Method Comparison =====")
    print(
        "{:<22} {:<7} {:<18} {:<22} {:<22} {:<22}".format(
            "Method", "Seeds", "Family", "Test MAE", "Test RMSE", "Test R2"
        )
    )
    print("-" * 120)
    for item in summary:
        print(
            "{:<22} {:<7} {:<18} {:<22} {:<22} {:<22}".format(
                item["method"],
                item["num_seeds"],
                item["family"],
                fmt_metric(item, "test_mae"),
                fmt_metric(item, "test_rmse"),
                fmt_metric(item, "test_r2"),
            )
        )

    if SUMMARY_CSV.exists():
        df = pd.read_csv(SUMMARY_CSV)
        print(f"\nSummary CSV: {SUMMARY_CSV}")
        if not df.empty:
            best = df.sort_values("test_mae_mean").iloc[0]
            print(f"Best by test MAE: {best['method']} ({best['test_mae_mean']:.6f})")

    paper_table = build_paper_table(summary)
    save_csv_with_fallback(paper_table, PAPER_TABLE_CSV)
    write_markdown_table(paper_table, PAPER_TABLE_MD)
    print(f"Paper table CSV: {PAPER_TABLE_CSV}")
    print(f"Paper table Markdown: {PAPER_TABLE_MD}")


if __name__ == "__main__":
    main()
