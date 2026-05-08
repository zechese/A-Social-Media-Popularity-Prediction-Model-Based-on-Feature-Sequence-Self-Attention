import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_1.methods import MODEL_DIR, OUTPUT_DIR, build_frozen_loader, build_representative_model, move_batch_to_device


FEATURE_LABELS = [
    "title",
    "tags",
    "description",
    "category",
    "user_id",
    "cover",
    "subscribers",
    "duration",
    "title_length",
    "tag_num",
    "desc_length",
    "day1_popularity",
]

PAPER_FEATURE_LABELS = [
    "Title",
    "Tags",
    "Desc.",
    "Cat.",
    "User",
    "Cover",
    "Subs.",
    "Duration",
    "TitleLen",
    "TagNum",
    "DescLen",
    "Day1Pop",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Plot real attention heatmap for the proposed model.")
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "proposed_model_seed_42.pth")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--sample-indices", nargs="+", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "attention_heatmaps")
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--paper-style", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", type=str, default=None)
    parser.add_argument("--save-pdf", action="store_true")
    parser.add_argument("--color-scale", choices=["linear", "power", "log"], default="linear")
    parser.add_argument("--gamma", type=float, default=0.55)
    return parser.parse_args()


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


def collect_attention(model, args, device):
    loader, _ = build_frozen_loader(
        args.split,
        batch_size=args.batch_size,
        shuffle=False,
        max_samples=args.max_samples,
    )

    attention_sum = None
    sample_count = 0
    selected_matrix = None

    with torch.no_grad():
        seen = 0
        for batch in loader:
            batch_size = batch["label"].shape[0]
            batch = move_batch_to_device(batch, device)
            outputs = model(batch, return_attention=True)
            weights = outputs["attention_weights"].detach().cpu()

            if attention_sum is None:
                attention_sum = weights.sum(dim=0)
            else:
                attention_sum += weights.sum(dim=0)
            sample_count += weights.shape[0]

            if args.sample_index is not None and selected_matrix is None:
                if seen <= args.sample_index < seen + batch_size:
                    selected_matrix = weights[args.sample_index - seen]
            seen += batch_size

    if sample_count == 0:
        raise ValueError("No samples were loaded for attention visualization.")

    if args.sample_index is not None:
        if selected_matrix is None:
            raise IndexError(f"sample-index {args.sample_index} is outside loaded {args.split} split.")
        return selected_matrix.numpy(), 1

    return (attention_sum / sample_count).numpy(), sample_count


def collect_sample_attentions(model, args, device, sample_indices):
    target_indices = sorted(set(sample_indices))
    loader, _ = build_frozen_loader(
        args.split,
        batch_size=args.batch_size,
        shuffle=False,
        max_samples=args.max_samples,
    )

    matrices = {}
    with torch.no_grad():
        seen = 0
        for batch in loader:
            batch_size = batch["label"].shape[0]
            batch_start = seen
            batch_end = seen + batch_size
            needed = [idx for idx in target_indices if batch_start <= idx < batch_end]

            if needed:
                batch = move_batch_to_device(batch, device)
                outputs = model(batch, return_attention=True)
                weights = outputs["attention_weights"].detach().cpu()
                for idx in needed:
                    matrices[idx] = weights[idx - batch_start].numpy()

            seen = batch_end
            if len(matrices) == len(target_indices):
                break

    missing = [idx for idx in target_indices if idx not in matrices]
    if missing:
        raise IndexError(f"sample indices outside loaded {args.split} split: {missing}")
    return matrices


def save_matrix(matrix, labels, output_dir, prefix):
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / f"{prefix}.npy"
    csv_path = output_dir / f"{prefix}.csv"
    np.save(npy_path, matrix.astype(np.float32))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(csv_path, encoding="utf-8-sig")
    return npy_path, csv_path


def build_color_norm(matrix, color_scale="linear", gamma=0.55):
    vmax = max(float(matrix.max()), 1e-6)
    if color_scale == "power":
        return colors.PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
    if color_scale == "log":
        positive = matrix[matrix > 0]
        vmin = max(float(positive.min()) if positive.size else 1e-6, 1e-6)
        return colors.LogNorm(vmin=vmin, vmax=vmax)
    return colors.Normalize(vmin=0.0, vmax=vmax)


def save_heatmap(
    matrix,
    labels,
    output_dir,
    prefix,
    annotate=False,
    paper_style=False,
    dpi=300,
    cmap=None,
    save_pdf=False,
    color_scale="linear",
    gamma=0.55,
):
    png_path = output_dir / f"{prefix}.png"
    if paper_style:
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
        fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=dpi)
        chosen_cmap = cmap or "Blues"
    else:
        fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=dpi)
        chosen_cmap = cmap or "YlGnBu"

    norm = build_color_norm(matrix, color_scale=color_scale, gamma=gamma)
    image = ax.imshow(matrix, cmap=chosen_cmap, norm=norm, aspect="equal")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Attention weight", rotation=90)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45 if paper_style else 45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Key feature")
    ax.set_ylabel("Query feature")
    if not paper_style:
        ax.set_title("Feature Sequence Self-Attention Heatmap")

    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=5 if paper_style else 6)

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8 if paper_style else 0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    pdf_path = None
    if save_pdf or paper_style:
        pdf_path = output_dir / f"{prefix}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    args = parse_args()
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    model = load_model(args, device)

    sample_indices = []
    if args.sample_index is not None:
        sample_indices.append(args.sample_index)
    if args.sample_indices is not None:
        sample_indices.extend(args.sample_indices)
    if args.num_samples is not None:
        sample_indices.extend(range(args.num_samples))

    if sample_indices:
        matrices = collect_sample_attentions(model, args, device, sample_indices)
        labels = PAPER_FEATURE_LABELS if args.paper_style else FEATURE_LABELS
        print(f"Device: {device}")
        print(f"Attention source: {args.split}, sample_count={len(matrices)}")
        for idx in sorted(matrices):
            prefix = args.prefix
            if prefix is None:
                prefix = f"proposed_attention_{args.split}_sample_{idx}"
            elif len(matrices) > 1:
                prefix = f"{prefix}_sample_{idx}"
            npy_path, csv_path = save_matrix(matrices[idx], labels, args.output_dir, prefix)
            png_path, pdf_path = save_heatmap(
                matrices[idx],
                labels,
                args.output_dir,
                prefix,
                annotate=args.annotate,
                paper_style=args.paper_style,
                dpi=args.dpi,
                cmap=args.cmap,
                save_pdf=args.save_pdf,
                color_scale=args.color_scale,
                gamma=args.gamma,
            )
            print(f"Sample {idx} PNG: {png_path}")
            if pdf_path is not None:
                print(f"Sample {idx} PDF: {pdf_path}")
            print(f"Sample {idx} CSV: {csv_path}")
            print(f"Sample {idx} NPY: {npy_path}")
        return

    prefix = args.prefix
    if prefix is None:
        prefix = f"proposed_attention_{args.split}_mean"

    matrix, sample_count = collect_attention(model, args, device)
    labels = PAPER_FEATURE_LABELS if args.paper_style else FEATURE_LABELS
    npy_path, csv_path = save_matrix(matrix, labels, args.output_dir, prefix)
    png_path, pdf_path = save_heatmap(
        matrix,
        labels,
        args.output_dir,
        prefix,
        annotate=args.annotate,
        paper_style=args.paper_style,
        dpi=args.dpi,
        cmap=args.cmap,
        save_pdf=args.save_pdf,
        color_scale=args.color_scale,
        gamma=args.gamma,
    )

    print(f"Device: {device}")
    print(f"Attention source: {args.split}, samples={sample_count}")
    print(f"Saved PNG: {png_path}")
    if pdf_path is not None:
        print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved NPY: {npy_path}")


if __name__ == "__main__":
    main()
