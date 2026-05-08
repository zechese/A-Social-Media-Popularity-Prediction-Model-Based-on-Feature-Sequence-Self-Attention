import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_1.methods import (
    MODEL_DIR,
    OUTPUT_DIR,
    PRED_DIR,
    build_frozen_loader,
    build_representative_model,
    compute_metrics,
    move_batch_to_device,
)


CUSTOM_CMAPS = {
    "paper_warm": LinearSegmentedColormap.from_list(
        "paper_warm",
        [
            "#4b225f",
            "#7a2b73",
            "#ad3775",
            "#d94d63",
            "#eb735f",
            "#f1a273",
            "#f4bb8a",
        ],
    )
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot prediction error scatter for the proposed model.")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "proposed_model_seed_42.pth")
    parser.add_argument("--prediction", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "error_scatter")
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--paper-style", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", type=str, default="paper_warm")
    parser.add_argument("--color-scale", choices=["linear", "power", "log"], default="power")
    parser.add_argument("--gamma", type=float, default=0.55)
    parser.add_argument("--plot-kind", choices=["scatter", "hexbin", "residual"], default="scatter")
    parser.add_argument("--gridsize", type=int, default=85)
    return parser.parse_args()


def prediction_path(split):
    return PRED_DIR / f"proposed_model_seed_42_{split}_pred.npy"


def load_labels(split, batch_size, max_samples=None):
    loader, _ = build_frozen_loader(split, batch_size, shuffle=False, max_samples=max_samples)
    labels = []
    for batch in loader:
        labels.append(batch["label"].detach().cpu().numpy().reshape(-1))
    return np.concatenate(labels)


def load_model(args, device):
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_args = SimpleNamespace(**checkpoint.get("config", {}))
    model_args.use_gpu = args.use_gpu
    if not hasattr(model_args, "hidden_dim"):
        model_args.hidden_dim = 256

    model = build_representative_model("proposed_model", model_args).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def infer_predictions(args, device):
    model = load_model(args, device)
    loader, _ = build_frozen_loader(args.split, args.batch_size, shuffle=False, max_samples=args.max_samples)
    preds = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            labels.append(batch["label"].detach().cpu().numpy().reshape(-1))
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            preds.append(outputs["main_pred"].detach().cpu().numpy().reshape(-1))
    return np.concatenate(labels), np.concatenate(preds)


def load_data(args, device):
    pred_path = args.prediction or prediction_path(args.split)
    if pred_path.exists() and args.max_samples is None:
        y_pred = np.load(pred_path).reshape(-1)
        y_true = load_labels(args.split, args.batch_size)
        if len(y_true) != len(y_pred):
            raise ValueError(f"Prediction and label lengths differ: {len(y_pred)} vs {len(y_true)}")
        return y_true, y_pred, pred_path

    y_true, y_pred = infer_predictions(args, device)
    return y_true, y_pred, None


def downsample(y_true, y_pred, max_points, seed):
    if max_points is None or len(y_true) <= max_points:
        return y_true, y_pred
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(y_true), size=max_points, replace=False))
    return y_true[indices], y_pred[indices]


def build_color_norm(values, color_scale="power", gamma=0.55):
    vmax = max(float(values.max()), 1e-6)
    if color_scale == "power":
        return colors.PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
    if color_scale == "log":
        positive = values[values > 0]
        vmin = max(float(positive.min()) if positive.size else 1e-6, 1e-6)
        return colors.LogNorm(vmin=vmin, vmax=vmax)
    return colors.Normalize(vmin=0.0, vmax=vmax)


def resolve_cmap(name):
    if name.endswith("_r"):
        base_name = name[:-2]
        if base_name in CUSTOM_CMAPS:
            return CUSTOM_CMAPS[base_name].reversed()
    return CUSTOM_CMAPS.get(name, name)


def setup_figure(args):
    if args.paper_style:
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 9,
                "axes.labelsize": 10,
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        return plt.subplots(figsize=(6.8, 5.4), dpi=args.dpi)
    return plt.subplots(figsize=(8.2, 6.2), dpi=args.dpi)


def style_axis(ax):
    ax.grid(True, color="#e8e8e8", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#4a4a4a")


def save_outputs(y_true, y_pred, metrics, args, prefix):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{prefix}.csv"
    pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "residual": y_pred - y_true,
            "absolute_error": np.abs(y_pred - y_true),
        }
    ).to_csv(csv_path, index=False, encoding="utf-8-sig")

    metrics_path = args.output_dir / f"{prefix}_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False, encoding="utf-8-sig")
    return csv_path, metrics_path


def save_scatter(y_true, y_pred, args, prefix):
    fig, ax = setup_figure(args)

    abs_error = np.abs(y_pred - y_true)
    norm = build_color_norm(abs_error, color_scale=args.color_scale, gamma=args.gamma)
    order = np.argsort(abs_error)[::-1]
    scatter = ax.scatter(
        y_true[order],
        y_pred[order],
        c=abs_error[order],
        s=6 if args.paper_style else 8,
        cmap=resolve_cmap(args.cmap),
        norm=norm,
        alpha=0.38 if args.paper_style else 0.45,
        linewidths=0,
        rasterized=True,
    )

    lower = float(min(y_true.min(), y_pred.min()))
    upper = float(max(y_true.max(), y_pred.max()))
    margin = (upper - lower) * 0.04
    lower -= margin
    upper += margin

    ax.plot([lower, upper], [lower, upper], color="#2f2f2f", linewidth=1.0, linestyle="--", label="Ideal prediction")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("True popularity")
    ax.set_ylabel("Predicted popularity")
    style_axis(ax)

    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Absolute error", rotation=90)
    ax.legend(frameon=False, loc="upper left")
    if not args.paper_style:
        ax.set_title("Prediction Error Scatter")

    fig.tight_layout()
    png_path = args.output_dir / f"{prefix}.png"
    pdf_path = args.output_dir / f"{prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def save_hexbin(y_true, y_pred, args, prefix):
    fig, ax = setup_figure(args)
    lower = float(min(y_true.min(), y_pred.min()))
    upper = float(max(y_true.max(), y_pred.max()))
    margin = (upper - lower) * 0.04
    lower -= margin
    upper += margin

    hb = ax.hexbin(
        y_true,
        y_pred,
        gridsize=args.gridsize,
        extent=(lower, upper, lower, upper),
        mincnt=1,
        bins="log",
        cmap=resolve_cmap(args.cmap),
        linewidths=0,
    )
    ax.plot([lower, upper], [lower, upper], color="#2f2f2f", linewidth=1.0, linestyle="--", label="Ideal prediction")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("True popularity")
    ax.set_ylabel("Predicted popularity")
    style_axis(ax)
    colorbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Point density (log)", rotation=90)
    ax.legend(frameon=False, loc="upper left")
    if not args.paper_style:
        ax.set_title("Prediction Density Scatter")

    fig.tight_layout()
    png_path = args.output_dir / f"{prefix}.png"
    pdf_path = args.output_dir / f"{prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def save_residual(y_true, y_pred, args, prefix):
    fig, ax = setup_figure(args)
    residual = y_pred - y_true
    abs_error = np.abs(residual)
    norm = build_color_norm(abs_error, color_scale=args.color_scale, gamma=args.gamma)
    order = np.argsort(abs_error)[::-1]
    scatter = ax.scatter(
        y_true[order],
        residual[order],
        c=abs_error[order],
        s=6 if args.paper_style else 8,
        cmap=resolve_cmap(args.cmap),
        norm=norm,
        alpha=0.38 if args.paper_style else 0.45,
        linewidths=0,
        rasterized=True,
    )
    ax.axhline(0.0, color="#2f2f2f", linewidth=1.0, linestyle="--", label="Zero error")
    limit = float(np.percentile(np.abs(residual), 99.5))
    limit = max(limit, 1e-6)
    ax.set_ylim(-limit * 1.12, limit * 1.12)
    ax.set_xlabel("True popularity")
    ax.set_ylabel("Prediction residual")
    style_axis(ax)
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Absolute error", rotation=90)
    ax.legend(frameon=False, loc="upper left")
    if not args.paper_style:
        ax.set_title("Prediction Residual Scatter")

    fig.tight_layout()
    png_path = args.output_dir / f"{prefix}.png"
    pdf_path = args.output_dir / f"{prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    args = parse_args()
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    prefix = args.prefix or f"proposed_error_scatter_{args.split}"

    y_true, y_pred, pred_path = load_data(args, device)
    metrics = compute_metrics(y_true, y_pred)
    plot_true, plot_pred = downsample(y_true, y_pred, args.max_points, args.sample_seed)

    csv_path, metrics_path = save_outputs(y_true, y_pred, metrics, args, prefix)
    if args.plot_kind == "hexbin":
        png_path, pdf_path = save_hexbin(plot_true, plot_pred, args, prefix)
    elif args.plot_kind == "residual":
        png_path, pdf_path = save_residual(plot_true, plot_pred, args, prefix)
    else:
        png_path, pdf_path = save_scatter(plot_true, plot_pred, args, prefix)

    print(f"Device: {device}")
    print(f"Split: {args.split}, samples={len(y_true)}, plotted={len(plot_true)}")
    if pred_path is not None:
        print(f"Prediction source: {pred_path}")
    print(f"MAE={metrics['mae']:.6f}, RMSE={metrics['rmse']:.6f}, R2={metrics['r2']:.6f}")
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved metrics CSV: {metrics_path}")


if __name__ == "__main__":
    main()
