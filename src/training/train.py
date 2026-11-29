"""Training and validation pipeline for melanoma classification."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from pathlib import Path
from typing import Dict, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import DermoscopyDataset, get_transforms
from src.evaluation.statistics import compute_classification_metrics, find_optimal_threshold
from src.models.classifier import MelanomaMCDropoutNet
from src.utils.reproducibility import get_device, save_json, set_seed


def iter_prefetched(loader: DataLoader, max_prefetch: int = 4) -> Iterator:
    """Overlap single-process CPU JPEG loading/transforms with GPU compute via threading."""
    q: queue.Queue = queue.Queue(maxsize=max_prefetch)
    sentinel = object()

    def _producer() -> None:
        try:
            for batch in loader:
                q.put(batch)
        finally:
            q.put(sentinel)

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item
    t.join()


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y, _ in iter_prefetched(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            losses.append(float(loss.item()) * len(y))
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.detach().cpu().numpy())

    total_n = len(loader.dataset)
    mean_loss = float(sum(losses) / max(total_n, 1))
    return mean_loss, np.concatenate(all_labels), np.concatenate(all_probs)


def train_model(
    splits_csv: Path,
    image_dir: Path,
    preprocessing_tag: str,
    backbone: str = "resnet50",
    dropout_p: float = 0.3,
    img_size: int = 224,
    batch_size: int = 32,
    epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 6,
    seed: int = 42,
    weights_dir: Path = Path("weights"),
    results_dir: Path = Path("results"),
) -> Dict[str, object]:
    set_seed(seed)
    device = get_device()

    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = DermoscopyDataset(train_df, image_dir, transform=get_transforms(img_size, is_train=True))
    val_ds = DermoscopyDataset(val_df, image_dir, transform=get_transforms(img_size, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Positive class weight computed strictly on training split
    n_pos = float((train_df["melanoma_label"] == 1).sum())
    n_neg = float((train_df["melanoma_label"] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

    model = MelanomaMCDropoutNet(backbone=backbone, pretrained=True, dropout_p=dropout_p).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    run_name = f"{backbone}_{preprocessing_tag}_seed{seed}"
    ckpt_path = weights_dir / f"{run_name}.pt"
    log_path = results_dir / "logs" / f"{run_name}_history.csv"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = -1.0
    best_epoch = 0
    best_val_thr = 0.5
    no_improve = 0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for x, y, _ in tqdm(iter_prefetched(train_loader), total=len(train_loader), desc=f"[{run_name}] Epoch {epoch}/{epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * len(y)

        scheduler.step()
        train_loss = train_loss_sum / len(train_ds)
        val_loss, val_y, val_p = evaluate_epoch(model, val_loader, criterion, device)
        val_auc = float(roc_auc_score(val_y, val_p))
        val_thr = find_optimal_threshold(val_y, val_p, criterion="youden")
        val_metrics = compute_classification_metrics(val_y, val_p, threshold=val_thr)

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "val_f1": val_metrics["f1"],
            "val_sens": val_metrics["sensitivity"],
            "val_spec": val_metrics["specificity"],
            "val_thr": val_thr,
        }
        history.append(row)
        print(
            f"[{run_name}] Ep {epoch:02d} | tr_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_AUC={val_auc:.4f} val_F1={val_metrics['f1']:.4f} "
            f"(Sens={val_metrics['sensitivity']:.3f}, Spec={val_metrics['specificity']:.3f})"
        )

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = epoch
            best_val_thr = val_thr
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": backbone,
                    "dropout_p": dropout_p,
                    "preprocessing": preprocessing_tag,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_auc": best_val_auc,
                    "val_threshold": best_val_thr,
                    "pos_weight": float(pos_weight.item()),
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{run_name}] Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    pd.DataFrame(history).to_csv(log_path, index=False)
    elapsed_min = (time.time() - t_start) / 60.0
    summary = {
        "run_name": run_name,
        "backbone": backbone,
        "preprocessing": preprocessing_tag,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "val_threshold": best_val_thr,
        "elapsed_min": round(elapsed_min, 2),
        "checkpoint": str(ckpt_path),
    }
    save_json(summary, results_dir / "logs" / f"{run_name}_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-csv", type=Path, default=Path("data/isic2019_splits.csv"))
    parser.add_argument("--preprocessing", choices=["original", "dullrazor"], required=True)
    parser.add_argument("--backbone", default="efficientnet_b0")
    parser.add_argument("--dropout-p", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = Path("data/raw/isic2019") if args.preprocessing == "original" else Path("data/processed/isic2019")
    train_model(
        splits_csv=args.splits_csv,
        image_dir=img_dir,
        preprocessing_tag=args.preprocessing,
        backbone=args.backbone,
        dropout_p=args.dropout_p,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
