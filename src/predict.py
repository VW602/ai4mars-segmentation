"""Run the trained model and save prediction figures.

By default it picks images from the validation split, using the same seed and
split ratio stored in the checkpoint, so it never scores training images by
accident.

Examples (run from the repo root):
    python -m src.predict --num-images 4
    python -m src.predict --image path/to/photo.JPG
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config, get_device  # noqa: E402
from src.dataset import (MarsDataset, clean_label, find_samples,  # noqa: E402
                         get_val_transform, split_samples)
from src.model import build_model  # noqa: E402

# Soil, Bedrock, Sand, Big Rock, and gray for unlabeled pixels.
CLASS_COLORS = ["#c2a878", "#7a4b2a", "#e8d27a", "#3b3b3b"]
UNLABELED_COLOR = "#d0d0d0"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Predict terrain classes on AI4Mars images.")
    p.add_argument("--checkpoint", default=os.path.join(Config.CHECKPOINT_DIR, "best_model.pth"))
    p.add_argument("--img-dir", default=Config.IMG_DIR)
    p.add_argument("--lbl-dir", default=Config.LBL_DIR)
    p.add_argument("--output-dir", default=os.path.join(Config.OUTPUT_DIR, "predictions"))
    p.add_argument("--num-images", type=int, default=4,
                   help="How many validation images to save.")
    p.add_argument("--image", default=None,
                   help="Run on this image instead of the validation split.")
    p.add_argument("--label", default=None,
                   help="Optional ground truth mask for --image.")
    p.add_argument("--split", default="val", choices=["val", "train"],
                   help="Which split to sample from. Defaults to validation.")
    p.add_argument("--val-split", type=float, default=None,
                   help="Override the split ratio (default: value stored in the checkpoint).")
    p.add_argument("--seed", type=int, default=None,
                   help="Override the split seed (default: value stored in the checkpoint).")
    p.add_argument("--max-samples", type=int, default=None,
                   help="Override the sample cap (default: value stored in the checkpoint).")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    return p.parse_args(argv)


def load_checkpoint(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first.")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt
    # Older plain state_dict files.
    return {"model_state": ckpt, "arch": Config.ARCH, "encoder": Config.ENCODER}


def colorize(mask):
    colors = np.array([matplotlib.colors.to_rgb(c) for c in CLASS_COLORS])
    out = np.zeros(mask.shape + (3,), dtype=np.float32)
    for c in range(len(CLASS_COLORS)):
        out[mask == c] = colors[c]
    out[mask >= Config.NUM_CLASSES] = matplotlib.colors.to_rgb(UNLABELED_COLOR)
    return out


def legend_handles(include_unlabeled):
    handles = [Patch(facecolor=c, edgecolor="black", label=n)
               for c, n in zip(CLASS_COLORS, Config.CLASS_NAMES)]
    if include_unlabeled:
        handles.append(Patch(facecolor=UNLABELED_COLOR, edgecolor="black", label="Unlabeled"))
    return handles


def prepare_image(image_gray, img_size):
    resized = cv2.resize(image_gray, (img_size, img_size))
    return np.stack([resized] * 3, axis=-1)


@torch.no_grad()
def predict_mask(model, image_rgb, transform, device):
    tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(device)
    logits = model(tensor)
    return logits.argmax(dim=1).squeeze(0).cpu().numpy()


def save_figure(image_rgb, pred, label, title, out_path):
    panels = [("Image", image_rgb[:, :, 0], "gray")]
    if label is not None:
        panels.append(("Ground truth", colorize(label), None))
    panels.append(("Prediction", colorize(pred), None))
    overlay = image_rgb.astype(np.float32) / 255.0
    blended = 0.55 * overlay + 0.45 * colorize(pred)
    panels.append(("Prediction overlay", np.clip(blended, 0, 1), None))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
    for ax, (name, data, cmap) in zip(np.atleast_1d(axes), panels):
        if cmap:
            ax.imshow(data, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(data)
        ax.set_title(name)
        ax.axis("off")

    include_unlabeled = label is not None and bool(np.any(label == Config.IGNORE_INDEX))
    fig.legend(handles=legend_handles(include_unlabeled), loc="lower center",
               ncol=len(CLASS_COLORS) + int(include_unlabeled), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def class_summary(mask):
    ids, counts = np.unique(mask, return_counts=True)
    names = []
    for i in ids:
        names.append(Config.CLASS_NAMES[i] if i < Config.NUM_CLASSES else "Unlabeled")
    return ", ".join(names)


def run_validation(args, model, ckpt, device, transform):
    val_split = args.val_split if args.val_split is not None else ckpt.get("val_split", Config.VAL_SPLIT)
    seed = args.seed if args.seed is not None else ckpt.get("seed", Config.SEED)
    if args.max_samples is not None:
        max_samples = None if args.max_samples == 0 else args.max_samples
    else:
        max_samples = ckpt.get("max_samples", Config.MAX_SAMPLES)
    img_size = ckpt.get("img_size", Config.IMG_SIZE)

    samples = find_samples(args.img_dir, args.lbl_dir, max_samples)
    if not samples:
        raise FileNotFoundError(f"No image/label pairs found in {args.img_dir} and {args.lbl_dir}.")
    train_samples, val_samples = split_samples(samples, val_split, seed)
    chosen = val_samples if args.split == "val" else train_samples
    ds = MarsDataset(args.img_dir, args.lbl_dir, samples=chosen, img_size=img_size)

    n = min(args.num_images, len(ds))
    print(f"Using {args.split} split: {len(ds)} images (val split {val_split}, seed {seed}). "
          f"Saving {n}.")
    for i in range(n):
        image_rgb, label = ds.load_raw(i)
        pred = predict_mask(model, image_rgb, transform, device)
        name = os.path.splitext(ds.samples[i][0])[0]
        out_path = os.path.join(args.output_dir, f"{args.split}_{name}.png")
        save_figure(image_rgb, pred, label, ds.samples[i][0], out_path)
        print(f"  {ds.samples[i][0]} | truth: {class_summary(label)} | "
              f"prediction: {class_summary(pred)} | saved {out_path}")


def run_single(args, model, ckpt, device, transform):
    img_size = ckpt.get("img_size", Config.IMG_SIZE)
    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    image_rgb = prepare_image(image, img_size)

    label = None
    if args.label:
        label = cv2.imread(args.label, cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f"Could not read label: {args.label}")
        label = clean_label(cv2.resize(label, (img_size, img_size), interpolation=cv2.INTER_NEAREST))

    pred = predict_mask(model, image_rgb, transform, device)
    name = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.output_dir, f"image_{name}.png")
    save_figure(image_rgb, pred, label, os.path.basename(args.image), out_path)
    print(f"{os.path.basename(args.image)} | prediction: {class_summary(pred)} | saved {out_path}")


def main(argv=None):
    args = parse_args(argv)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)

    model = build_model(ckpt.get("arch", Config.ARCH), ckpt.get("encoder", Config.ENCODER),
                        encoder_weights=None, classes=ckpt.get("num_classes", Config.NUM_CLASSES))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Device: {device} | Loaded {args.checkpoint}")
    if "val_miou" in ckpt:
        print(f"Checkpoint from epoch {ckpt.get('epoch')} with val mIoU {ckpt['val_miou']:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    transform = get_val_transform()

    if args.image:
        run_single(args, model, ckpt, device, transform)
    else:
        run_validation(args, model, ckpt, device, transform)


if __name__ == "__main__":
    main()
