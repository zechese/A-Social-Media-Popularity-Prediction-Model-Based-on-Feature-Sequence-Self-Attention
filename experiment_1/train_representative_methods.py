import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_1.methods import (
    ALL_METHODS,
    DEFAULT_METHODS,
    MODEL_DIR,
    OUTPUT_DIR,
    PRED_DIR,
    TRAIN_RESULTS_PATH,
    build_hyfea_catboost,
    build_frozen_loader,
    build_representative_model,
    compute_metrics,
    load_hyfea_features,
    method_metadata,
    move_batch_to_device,
    save_json,
    save_hyfea_catboost,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train representative methods for Experiment 1.")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ding-l2", type=float, default=1e-3)
    parser.add_argument("--lambda-l2", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--hyfea-iterations", type=int, default=1000)
    parser.add_argument("--hyfea-learning-rate", type=float, default=0.03)
    parser.add_argument("--hyfea-depth", type=int, default=8)
    parser.add_argument("--hyfea-l2-leaf-reg", type=float, default=6.0)
    parser.add_argument("--hyfea-early-stopping-rounds", type=int, default=100)
    parser.add_argument("--hyfea-task-type", choices=["CPU", "GPU"], default=None)
    parser.add_argument("--hyfea-verbose", type=int, default=100)
    return parser.parse_args()


def model_path(method, seed):
    suffix = ".cbm" if method == "hyfea_catboost" else ".pth"
    return MODEL_DIR / f"{method}_seed_{seed}{suffix}"


def prediction_path(method, split, seed):
    return PRED_DIR / f"{method}_seed_{seed}_{split}_pred.npy"


def l2_regularization(model, target):
    params = [param.pow(2).sum() for param in model.parameters() if param.requires_grad]
    if not params:
        return target.new_tensor(0.0)
    return torch.stack(params).sum()


def compute_representative_loss(method, outputs, target, model, args):
    if method == "ding2019_dnn":
        criterion = torch.nn.MSELoss()
        main_loss = criterion(outputs["main_pred"], target)
        l2_loss = l2_regularization(model, target)
        return main_loss + args.ding_l2 * l2_loss, main_loss, l2_loss

    if method in {"lin2022_mmsa", "xu2020_modal_attention", "proposed_model"}:
        criterion = torch.nn.SmoothL1Loss()
        main_loss = criterion(outputs["main_pred"], target)
        l2_loss = l2_regularization(model, target)
        return main_loss + args.lambda_l2 * l2_loss, main_loss, l2_loss

    raise ValueError(f"Loss is not implemented for representative method: {method}")


def initialize_method_state(method, model, train_loader, device):
    if method not in {"lin2022_mmsa", "xu2020_modal_attention"}:
        return
    dataset = train_loader.dataset
    num = dataset.num
    mean = num.mean(dim=0).to(device)
    std = num.std(dim=0, unbiased=False).to(device)
    model.set_numeric_stats(mean, std)


def build_optimizer(method, model, args):
    if method in {"lin2022_mmsa", "xu2020_modal_attention", "proposed_model"}:
        return torch.optim.AdamW(model.parameters(), lr=args.lr)
    return torch.optim.Adam(model.parameters(), lr=args.lr)


def evaluate_model(method, model, loader, device, args):
    model.eval()
    preds = []
    labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            loss, _, _ = compute_representative_loss(method, outputs, batch["label"], model, args)
            total_loss += loss.item()
            preds.append(outputs["main_pred"].detach().cpu().numpy().reshape(-1))
            labels.append(batch["label"].detach().cpu().numpy().reshape(-1))

    y_true = np.concatenate(labels)
    y_pred = np.concatenate(preds)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader)
    return y_true, y_pred, metrics


def train_one_method(method, args, device):
    if method == "hyfea_catboost":
        return train_hyfea_catboost(method, args)

    train_loader, train_size = build_frozen_loader(
        "train",
        args.batch_size,
        shuffle=True,
        max_samples=args.max_train_samples,
    )
    val_loader, val_size = build_frozen_loader(
        "val",
        args.batch_size,
        shuffle=False,
        max_samples=args.max_eval_samples,
    )

    model = build_representative_model(method, args).to(device)
    initialize_method_state(method, model, train_loader, device)
    optimizer = build_optimizer(method, model, args)

    best_state = None
    best_epoch = 0
    best_val_mae = float("inf")
    start = perf_counter()
    metadata = method_metadata(method)

    print(
        f"{method}: train_size={train_size}, val_size={val_size}, "
        f"loss={metadata['loss']}",
        flush=True,
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_main_loss = 0.0
        total_l2_loss = 0.0
        desc = f"{method} seed {args.seed} epoch {epoch + 1}"

        for batch in tqdm(train_loader, desc=desc):
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            loss, main_loss, l2_loss = compute_representative_loss(
                method,
                outputs,
                batch["label"],
                model,
                args,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_main_loss += main_loss.item()
            total_l2_loss += l2_loss.item()

        _, _, val_metrics = evaluate_model(method, model, val_loader, device, args)
        if (epoch + 1) % max(1, args.verbose) == 0 or epoch == 0:
            print(
                f"{method} epoch={epoch + 1} "
                f"train_total={total_loss / len(train_loader):.6f} "
                f"train_main={total_main_loss / len(train_loader):.6f} "
                f"train_l2={total_l2_loss / len(train_loader):.6f} "
                f"val_mae={val_metrics['mae']:.6f} "
                f"val_rmse={val_metrics['rmse']:.6f} "
                f"val_r2={val_metrics['r2']:.6f}",
                flush=True,
            )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    train_seconds = perf_counter() - start
    _, val_pred, val_metrics = evaluate_model(method, model, val_loader, device, args)

    path = model_path(method, args.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "method": method,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "config": vars(args),
            "val_metrics": val_metrics,
        },
        path,
    )

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path(method, "val", args.seed), val_pred.astype(np.float32))

    return {
        "method": method,
        "family": metadata["family"],
        "representative_role": metadata["representative_role"],
        "input": metadata["input"],
        "loss": metadata["loss"],
        "seed": args.seed,
        "model_path": str(path),
        "used_gpu": device.type == "cuda",
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        **{f"val_{key}": value for key, value in val_metrics.items()},
    }


def train_hyfea_catboost(method, args):
    x_train, y_train = load_hyfea_features("train", max_samples=args.max_train_samples)
    x_val, y_val = load_hyfea_features("val", max_samples=args.max_eval_samples)
    metadata = method_metadata(method)

    print(
        f"{method}: train_size={len(y_train)}, val_size={len(y_val)}, "
        f"feature_dim={x_train.shape[1]}, loss={metadata['loss']}",
        flush=True,
    )

    start = perf_counter()
    model = build_hyfea_catboost(args)
    used_gpu = model.get_param("task_type") == "GPU"
    try:
        model.fit(x_train, y_train, eval_set=(x_val, y_val), use_best_model=True)
    except Exception as exc:
        if model.get_param("task_type") != "GPU":
            raise
        print(f"{method}: GPU training failed, retrying on CPU. Reason: {exc}", flush=True)
        model = build_hyfea_catboost(args, force_cpu=True)
        model.fit(x_train, y_train, eval_set=(x_val, y_val), use_best_model=True)
        used_gpu = False

    train_seconds = perf_counter() - start
    val_pred = model.predict(x_val)
    val_metrics = compute_metrics(y_val, val_pred)
    best_iteration = model.get_best_iteration()
    best_epoch = int(best_iteration) + 1 if best_iteration is not None else ""

    path = model_path(method, args.seed)
    save_hyfea_catboost(model, path)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(prediction_path(method, "val", args.seed), val_pred.astype(np.float32))

    return {
        "method": method,
        "family": metadata["family"],
        "representative_role": metadata["representative_role"],
        "input": metadata["input"],
        "loss": metadata["loss"],
        "seed": args.seed,
        "model_path": str(path),
        "used_gpu": used_gpu,
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "best_val_mae": val_metrics["mae"],
        **{f"val_{key}": value for key, value in val_metrics.items()},
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds if args.seeds is not None else [args.seed]
    print(f"Device: {device}")
    print(f"Methods: {args.methods}")
    print(f"Seeds: {seeds}")

    rows = []
    for seed in seeds:
        args.seed = seed
        set_seed(seed)
        for method in args.methods:
            print(f"\n===== Experiment 1 Train: {method} | seed={seed} =====", flush=True)
            rows.append(train_one_method(method, args, device))

    payload = {
        "metadata": {
            "description": "representative_method_comparison_for_experiment_1",
            "methods": args.methods,
            "seeds": seeds,
            "device": str(device),
            "selection_metric": "val_mae",
            "config": vars(args),
        },
        "runs": rows,
    }
    save_json(TRAIN_RESULTS_PATH, payload)
    print(f"\nSaved: {TRAIN_RESULTS_PATH}")


if __name__ == "__main__":
    main()
