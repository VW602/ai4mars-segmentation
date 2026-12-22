"""Train the AI4Mars segmentation model.

Run from the repo root:
    python -m src.train --epochs 40 --batch-size 12
"""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config, get_device  # noqa: E402
from src.dataset import build_datasets  # noqa: E402
from src.metrics import ConfusionMatrixMeter  # noqa: E402
from src.model import CombinedLoss, build_model  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train terrain segmentation on AI4Mars.")
    p.add_argument("--img-dir", default=Config.IMG_DIR)
    p.add_argument("--lbl-dir", default=Config.LBL_DIR)
    p.add_argument("--checkpoint-dir", default=Config.CHECKPOINT_DIR)
    p.add_argument("--checkpoint-name", default="best_model.pth")
    p.add_argument("--arch", default=Config.ARCH, choices=["unet", "deeplabv3plus"])
    p.add_argument("--encoder", default=Config.ENCODER)
    p.add_argument("--no-pretrained", action="store_true",
                   help="Train the encoder from scratch instead of ImageNet weights.")
    p.add_argument("--epochs", type=int, default=Config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    p.add_argument("--weight-decay", type=float, default=Config.WEIGHT_DECAY)
    p.add_argument("--img-size", type=int, default=Config.IMG_SIZE)
    p.add_argument("--val-split", type=float, default=Config.VAL_SPLIT)
    p.add_argument("--seed", type=int, default=Config.SEED)
    p.add_argument("--max-samples", type=int, default=Config.MAX_SAMPLES,
                   help="Cap on images used before splitting. 0 means use all.")
    p.add_argument("--num-workers", type=int, default=Config.NUM_WORKERS)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--no-class-weights", action="store_true",
                   help="Disable class weights in the cross entropy term.")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_ious(ious, names=Config.CLASS_NAMES):
    parts = []
    for name, value in zip(names, ious):
        parts.append(f"{name}: {'n/a' if np.isnan(value) else f'{value:.4f}'}")
    return " | ".join(parts)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, epochs):
    model.train()
    total = 0.0
    for images, masks in tqdm(loader, desc=f"Epoch {epoch}/{epochs} [train]", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    meter = ConfusionMatrixMeter()
    total = 0.0
    for images, masks in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        total += criterion(logits, masks).item()
        meter.update(logits.argmax(dim=1), masks)
    return total / max(1, len(loader)), meter


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    device = get_device() if args.device == "auto" else torch.device(args.device)
    max_samples = None if args.max_samples == 0 else args.max_samples

    train_ds, val_ds = build_datasets(
        img_dir=args.img_dir,
        lbl_dir=args.lbl_dir,
        val_split=args.val_split,
        seed=args.seed,
        max_samples=max_samples,
        img_size=args.img_size,
    )
    print(f"Device: {device}")
    print(f"Train images: {len(train_ds)} | Val images: {len(val_ds)} "
          f"(val split {args.val_split}, seed {args.seed})")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    encoder_weights = None if args.no_pretrained else Config.ENCODER_WEIGHTS
    model = build_model(args.arch, args.encoder, encoder_weights).to(device)
    print(f"Model: {args.arch} with {args.encoder} encoder "
          f"({'ImageNet' if encoder_weights else 'random'} weights)")

    class_weights = None if args.no_class_weights else Config.CLASS_WEIGHTS
    criterion = CombinedLoss(class_weights=class_weights).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, args.checkpoint_name)
    log_path = os.path.join(args.checkpoint_dir, "training_log.csv")

    best_miou = -1.0
    best_epoch = 0
    start = time.time()

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"]
                        + [f"iou_{n.lower().replace(' ', '_')}" for n in Config.CLASS_NAMES]
                        + ["val_miou", "lr"])

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                         device, epoch, args.epochs)
            val_loss, meter = evaluate(model, val_loader, criterion, device)
            ious = meter.per_class_iou()
            miou = meter.miou()
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()

            print(f"Epoch {epoch}/{args.epochs} | train loss: {train_loss:.4f} | "
                  f"val loss: {val_loss:.4f} | val mIoU: {miou:.4f} | lr: {lr_now:.6f}")
            print(f"  IoU  {format_ious(ious)}")

            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"]
                            + [f"{v:.6f}" for v in ious]
                            + [f"{miou:.6f}", f"{lr_now:.8f}"])
            f.flush()

            if not np.isnan(miou) and miou > best_miou:
                best_miou = miou
                best_epoch = epoch
                torch.save({
                    "model_state": model.state_dict(),
                    "arch": args.arch,
                    "encoder": args.encoder,
                    "num_classes": Config.NUM_CLASSES,
                    "img_size": args.img_size,
                    "epoch": epoch,
                    "val_miou": miou,
                    "val_split": args.val_split,
                    "seed": args.seed,
                    "max_samples": max_samples,
                }, ckpt_path)
                print(f"  Saved new best checkpoint to {ckpt_path} (val mIoU {miou:.4f})")

    minutes = (time.time() - start) / 60
    if best_epoch == 0:
        print("\nTraining finished but no checkpoint was saved (val mIoU was never valid).")
    else:
        print(f"\nTraining finished in {minutes:.1f} min. "
              f"Best val mIoU: {best_miou:.4f} at epoch {best_epoch}.")


if __name__ == "__main__":
    main()
