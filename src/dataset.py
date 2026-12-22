import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from config import Config

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def clean_label(label, num_classes=Config.NUM_CLASSES, ignore_index=Config.IGNORE_INDEX):
    """Keep class ids 0..num_classes-1 and turn everything else into ignore_index.

    In AI4Mars, 255 means "no label" (sky, rover hardware, terrain past 30 m).
    Those pixels must stay 255 so the loss and metrics can skip them. Any other
    unexpected value is also treated as unlabeled instead of being mapped to a
    real class.
    """
    label = np.asarray(label)
    valid = label < num_classes
    return np.where(valid, label, ignore_index).astype(np.uint8)


def find_samples(img_dir, lbl_dir, max_samples=None):
    """Pair images with labels that share the same file name (JPG vs png)."""
    samples = []
    for img_name in sorted(os.listdir(img_dir)):
        if not img_name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        lbl_name = os.path.splitext(img_name)[0] + ".png"
        lbl_path = os.path.join(lbl_dir, lbl_name)
        if not os.path.exists(lbl_path):
            continue
        label = cv2.imread(lbl_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            continue
        # Skip masks that have no labeled terrain at all.
        if np.any(label < Config.NUM_CLASSES):
            samples.append((img_name, lbl_name))
            if max_samples and len(samples) >= max_samples:
                break
    return samples


def split_samples(samples, val_split=Config.VAL_SPLIT, seed=Config.SEED):
    """Deterministic train/val split. Same seed gives the same split every time."""
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}")
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(samples) * val_split))) if len(samples) > 1 else 0
    val_idx = sorted(order[:n_val])
    train_idx = sorted(order[n_val:])
    train = [samples[i] for i in train_idx]
    val = [samples[i] for i in val_idx]
    return train, val


class MarsDataset(Dataset):
    """AI4Mars dataset. Loads grayscale rover images and segmentation masks."""

    def __init__(self, img_dir, lbl_dir, transform=None, samples=None,
                 max_samples=None, img_size=Config.IMG_SIZE):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.transform = transform
        self.img_size = img_size
        if samples is None:
            samples = find_samples(img_dir, lbl_dir, max_samples)
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def load_raw(self, idx):
        """Return the resized image (H, W, 3) and cleaned label (H, W) as numpy arrays."""
        img_name, lbl_name = self.samples[idx]
        image = cv2.imread(os.path.join(self.img_dir, img_name), cv2.IMREAD_GRAYSCALE)
        label = cv2.imread(os.path.join(self.lbl_dir, lbl_name), cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(f"Could not read {img_name} or {lbl_name}")

        size = (self.img_size, self.img_size)
        image = cv2.resize(image, size)
        label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)

        # The images are grayscale, repeat the channel so ImageNet weights apply.
        image = np.stack([image] * 3, axis=-1)
        label = clean_label(label)
        return image, label

    def __getitem__(self, idx):
        image, label = self.load_raw(idx)

        if self.transform:
            augmented = self.transform(image=image, mask=label)
            image = augmented["image"]
            label = augmented["mask"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            label = torch.from_numpy(label)

        return image, label.long()


def get_train_transform():
    """Augmentations that keep the horizon where it is.

    Rover photos always have the ground at the bottom and the sky at the top,
    so vertical flips and 90 degree rotations are not used. New pixels created
    by rotation or scaling get mask value 255 (ignored), not 0 (Soil).
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.9, 1.1),
            rotate=(-10, 10),
            fill=0,
            fill_mask=Config.IGNORE_INDEX,
            p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transform():
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def build_datasets(img_dir=Config.IMG_DIR, lbl_dir=Config.LBL_DIR,
                   val_split=Config.VAL_SPLIT, seed=Config.SEED,
                   max_samples=Config.MAX_SAMPLES, img_size=Config.IMG_SIZE):
    """Return (train_dataset, val_dataset) with augmentations only on train."""
    samples = find_samples(img_dir, lbl_dir, max_samples)
    if not samples:
        raise FileNotFoundError(
            f"No image/label pairs found in {img_dir} and {lbl_dir}. "
            "Check the dataset path (see README)."
        )
    train_samples, val_samples = split_samples(samples, val_split, seed)
    train_ds = MarsDataset(img_dir, lbl_dir, get_train_transform(), train_samples, img_size=img_size)
    val_ds = MarsDataset(img_dir, lbl_dir, get_val_transform(), val_samples, img_size=img_size)
    return train_ds, val_ds
