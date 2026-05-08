import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_1.methods import (
    ALL_METHODS,
    PAPER_TABLE_CSV,
    PAPER_TABLE_MD,
    PRED_DIR,
    SUMMARY_CSV,
    SUMMARY_JSON,
    TEST_RESULTS_CSV,
    TEST_RESULTS_PATH,
    TRAIN_RESULTS_PATH,
    build_frozen_loader,
    build_representative_model,
    compute_metrics,
    load_hyfea_catboost,
    load_hyfea_features,
    move_batch_to_device,
    save_csv_with_fallback,
    save_json,
)
from experiment_1.train_representative_methods import compute_representative_loss, prediction_path


def parse_args():
    parser = argparse.ArgumentParser(description="Test representative methods for Experiment 1.")
    parser.add_argument("--train-results", type=Path, default=TRAIN_RESULTS_PATH)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=None)
    parser.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    return parser.parse_args()


def load_train_payload(path):
    if not path.exists():
        raise FileNotFoundError(f"Training results not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_model(method, model, loader, device, model_args):
    model.eval()
    preds = []
    labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            loss, _, _ = compute_representative_loss(method, outputs, batch["label"], model, model_args)
            total_loss += loss.item()
            preds.append(outputs["main_pred"].detach().cpu().numpy().reshape(-1))
            labels.append(batch["label"].detach().cpu().numpy().reshape(-1))

    y_true = np.concatenate(labels)
    y_pred = np.concatenate(preds)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader)
    return y_pred, metrics


def test_one_run(run, args, device):
    method = run["method"]
    if method == "hyfea_catboost":
        return test_hyfea_run(run, args)

    checkpoint = torch.load(run["model_path"], map_location=device)
    model_args = SimpleNamespace(**checkpoint.get("config", {}))
    model_args.use_gpu = args.use_gpu
    model_args.batch_size = args.batch_size
    model_args.max_eval_samples = args.max_eval_samples

    model = build_representative_model(method, model_args).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_loader, _ = build_frozen_loader("val", args.batch_size, shuffle=False, max_samples=args.max_eval_samples)
    test_loader, _ = build_frozen_loader("test", args.batch_size, shuffle=False, max_samples=args.max_eval_samples)
    val_pred, val_metrics = evaluate_model(method, model, val_loader, device, model_args)
    test_pred, test_metrics = evaluate_model(method, model, test_loader, device, model_args)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path(method, "val", run["seed"]), val_pred.astype(np.float32))
    np.save(prediction_path(method, "test", run["seed"]), test_pred.astype(np.float32))

    return {
        **run,
        **{f"val_{key}": value for key, value in val_metrics.items()},
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }


def test_hyfea_run(run, args):
    method = run["method"]
    model = load_hyfea_catboost(run["model_path"])
    x_val, y_val = load_hyfea_features("val", max_samples=args.max_eval_samples)
    x_test, y_test = load_hyfea_features("test", max_samples=args.max_eval_samples)
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)
    val_metrics = compute_metrics(y_val, val_pred)
    test_metrics = compute_metrics(y_test, test_pred)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path(method, "val", run["seed"]), val_pred.astype(np.float32))
    np.save(prediction_path(method, "test", run["seed"]), test_pred.astype(np.float32))

    return {
        **run,
        **{f"val_{key}": value for key, value in val_metrics.items()},
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }


def summarize(rows):
    df = pd.DataFrame(rows)
    metric_cols = [
        "val_loss",
        "val_mae",
        "val_mse",
        "val_rmse",
        "val_r2",
        "test_loss",
        "test_mae",
        "test_mse",
        "test_rmse",
        "test_r2",
        "train_seconds",
        "best_epoch",
        "best_val_mae",
    ]
    summary = []
    for method, group in df.groupby("method", sort=False):
        item = {
            "method": method,
            "family": group["family"].iloc[0],
            "representative_role": group["representative_role"].iloc[0],
            "input": group["input"].iloc[0],
            "loss": group["loss"].iloc[0],
            "num_seeds": int(group["seed"].nunique()),
            "seeds": ",".join(str(seed) for seed in sorted(group["seed"].unique())),
        }
        for metric in metric_cols:
            if metric in group:
                item[f"{metric}_mean"] = float(group[metric].mean())
                item[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        summary.append(item)
    return summary


def build_paper_table(summary):
    df = pd.DataFrame(summary)
    if df.empty:
        return df

    def col(name):
        if name in df:
            return df[name]
        return pd.Series([np.nan] * len(df))

    table = pd.DataFrame(
        {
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
    table.insert(0, "rank_by_test_mae", range(1, len(table) + 1))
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
    args = parse_args()
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    payload = load_train_payload(args.train_results)
    rows = []

    for run in payload.get("runs", []):
        method = run["method"]
        if args.methods is not None and method not in args.methods:
            continue
        print(f"===== Experiment 1 Test: {method} | seed={run['seed']} =====", flush=True)
        row = test_one_run(run, args, device)
        print(
            f"{method} seed={run['seed']} "
            f"test_mae={row['test_mae']:.6f} "
            f"test_rmse={row['test_rmse']:.6f} "
            f"test_r2={row['test_r2']:.6f}",
            flush=True,
        )
        rows.append(row)

    summary = summarize(rows)
    result_payload = {
        "metadata": {
            **payload.get("metadata", {}),
            "source_train_results": str(args.train_results),
            "test_device": str(device),
            "max_eval_samples": args.max_eval_samples,
        },
        "runs": rows,
        "summary": summary,
    }
    save_json(TEST_RESULTS_PATH, result_payload)
    save_json(SUMMARY_JSON, {"metadata": result_payload["metadata"], "summary": summary})

    columns = [
        "method",
        "family",
        "representative_role",
        "input",
        "loss",
        "seed",
        "model_path",
        "used_gpu",
        "train_seconds",
        "best_epoch",
        "best_val_mae",
        "val_loss",
        "val_mae",
        "val_mse",
        "val_rmse",
        "val_r2",
        "test_loss",
        "test_mae",
        "test_mse",
        "test_rmse",
        "test_r2",
    ]
    save_csv_with_fallback(pd.DataFrame(rows).reindex(columns=columns), TEST_RESULTS_CSV)
    save_csv_with_fallback(pd.DataFrame(summary), SUMMARY_CSV)
    paper_table = build_paper_table(summary)
    save_csv_with_fallback(paper_table, PAPER_TABLE_CSV)
    write_markdown_table(paper_table, PAPER_TABLE_MD)
    print(f"\nSaved: {TEST_RESULTS_PATH}")
    print(f"Saved: {TEST_RESULTS_CSV}")
    print(f"Saved: {SUMMARY_JSON}")
    print(f"Saved: {SUMMARY_CSV}")
    print(f"Saved: {PAPER_TABLE_CSV}")
    print(f"Saved: {PAPER_TABLE_MD}")


if __name__ == "__main__":
    main()
