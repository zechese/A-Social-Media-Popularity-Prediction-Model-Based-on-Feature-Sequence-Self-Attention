import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "ablation" / "figures"

SECTION_RE = re.compile(r"^===== Train Ablation: (?P<model>\S+) \| seed=(?P<seed>\d+) =====$")
EPOCH_RE = re.compile(
    r"epoch=(?P<epoch>\d+) "
    r"train_total=(?P<train_total>[-+0-9.]+) "
    r"train_main=(?P<train_main>[-+0-9.]+) "
    r"train_l2=(?P<train_l2>[-+0-9.]+) "
    r"val_loss=(?P<val_loss>[-+0-9.]+) "
    r"val_mse=(?P<val_mse>[-+0-9.]+) "
    r"val_mae=(?P<val_mae>[-+0-9.]+)"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot paper-style training process curves from ablation logs.")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--model", type=str, default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--paper-style", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--curve-kind", choices=["full", "train-loss"], default="full")
    parser.add_argument("--loss-type", choices=["total", "main"], default="total")
    return parser.parse_args()


def find_latest_ablation_log():
    logs = sorted(DEFAULT_LOG_DIR.glob("ablation_train_*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not logs:
        raise FileNotFoundError(f"No ablation training logs found in {DEFAULT_LOG_DIR}")
    return logs[0]


def parse_training_log(path, model_name, seed):
    rows = []
    active = False
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            section_match = SECTION_RE.match(line)
            if section_match:
                active = section_match.group("model") == model_name and int(section_match.group("seed")) == seed
                continue
            if not active:
                continue
            epoch_match = EPOCH_RE.match(line)
            if epoch_match:
                row = {key: float(value) for key, value in epoch_match.groupdict().items()}
                row["epoch"] = int(row["epoch"])
                row["model"] = model_name
                row["seed"] = seed
                rows.append(row)

    if not rows:
        raise ValueError(f"No epoch records found for model={model_name}, seed={seed} in {path}")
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
    ax.grid(True, color="#e8e8e8", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#4a4a4a")


def plot_training_curve(df, args):
    configure_style(args.paper_style)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_loss, ax_mae) = plt.subplots(
        1,
        2,
        figsize=(10.6, 4.4) if args.paper_style else (12.0, 5.0),
        dpi=args.dpi,
        constrained_layout=True,
    )

    train_color = "#7a2b73"
    val_color = "#efaa7d"
    mae_color = "#4b225f"
    best_color = "#2f2f2f"

    best_idx = df["val_mae"].idxmin()
    best_epoch = int(df.loc[best_idx, "epoch"])

    ax_loss.plot(df["epoch"], df["train_main"], marker="o", linewidth=1.6, markersize=4, color=train_color, label="Train loss")
    ax_loss.plot(df["epoch"], df["val_loss"], marker="s", linewidth=1.6, markersize=4, color=val_color, label="Val loss")
    ax_loss.axvline(best_epoch, color=best_color, linestyle="--", linewidth=0.9)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("SmoothL1 loss")
    ax_loss.set_xticks(df["epoch"])
    ax_loss.legend(frameon=False)
    style_axis(ax_loss)

    ax_mae.plot(df["epoch"], df["val_mae"], marker="o", linewidth=1.8, markersize=4, color=mae_color, label="Val MAE")
    ax_mae.scatter([best_epoch], [df.loc[best_idx, "val_mae"]], s=42, color=val_color, edgecolor=best_color, linewidth=0.7, zorder=3)
    ax_mae.axvline(best_epoch, color=best_color, linestyle="--", linewidth=0.9, label=f"Best epoch {best_epoch}")
    ax_mae.set_xlabel("Epoch")
    ax_mae.set_ylabel("MAE")
    ax_mae.set_xticks(df["epoch"])
    ax_mae.legend(frameon=False)
    style_axis(ax_mae)

    if not args.paper_style:
        fig.suptitle(f"Training Curves ({args.model}, seed={args.seed})", fontsize=14)

    png_path = args.output_dir / f"{args.prefix}.png"
    pdf_path = args.output_dir / f"{args.prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_train_loss_curve(df, args):
    configure_style(args.paper_style)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=(6.8, 4.6) if args.paper_style else (8.0, 5.0),
        dpi=args.dpi,
        constrained_layout=True,
    )

    train_color = "#7a2b73"
    loss_column = "train_total" if args.loss_type == "total" else "train_main"
    ylabel = "Total training loss" if args.loss_type == "total" else "SmoothL1 loss"
    ax.plot(
        df["epoch"],
        df[loss_column],
        marker="o",
        linewidth=1.8,
        markersize=4.5,
        color=train_color,
        label="Train loss",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(df["epoch"])
    style_axis(ax)
    ax.legend(frameon=False)

    if not args.paper_style:
        ax.set_title(f"Training Loss Curve ({args.model}, seed={args.seed})")

    png_path = args.output_dir / f"{args.prefix}.png"
    pdf_path = args.output_dir / f"{args.prefix}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    args = parse_args()
    log_path = args.log or find_latest_ablation_log()
    if args.prefix is None:
        if args.curve_kind == "train-loss":
            args.prefix = f"training_{args.loss_type}_loss_{args.model}_seed_{args.seed}_paper"
        else:
            args.prefix = f"training_curve_{args.model}_seed_{args.seed}_paper"

    df = parse_training_log(log_path, args.model, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.prefix}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    if args.curve_kind == "train-loss":
        png_path, pdf_path = plot_train_loss_curve(df, args)
    else:
        png_path, pdf_path = plot_training_curve(df, args)

    best = df.loc[df["val_mae"].idxmin()]
    print(f"Log: {log_path}")
    print(f"Model: {args.model}, seed={args.seed}, epochs={len(df)}")
    print(f"Best epoch={int(best['epoch'])}, val_loss={best['val_loss']:.6f}, val_mae={best['val_mae']:.6f}")
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
