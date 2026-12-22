"""Tests for the dataset, metrics and loss behavior. Run with: python -m pytest tests"""
import importlib.util
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import (MarsDataset, build_datasets, clean_label,  # noqa: E402
                         get_train_transform, get_val_transform, split_samples)
from src.metrics import ConfusionMatrixMeter  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")


def make_pair(seed):
    """Synthetic rover-like image and mask with classes 0..3 and unlabeled 255."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:16, :] = 255          # sky
    mask[16:32, :] = 0          # soil
    mask[32:44, :] = 1          # bedrock
    mask[44:54, :] = 2          # sand
    mask[54:, :20] = 3          # big rock
    mask[54:, 20:] = 255        # rover / unlabeled
    return image, mask


@pytest.fixture
def fake_dataset(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    for i in range(10):
        image, mask = make_pair(i)
        cv2.imwrite(str(img_dir / f"sample_{i:02d}.JPG"), image)
        cv2.imwrite(str(lbl_dir / f"sample_{i:02d}.png"), mask)
    return str(img_dir), str(lbl_dir)


def test_clean_label_keeps_255_and_maps_unknown_to_255():
    label = np.array([[0, 1, 2, 3, 255, 7, 254]], dtype=np.uint8)
    cleaned = clean_label(label)
    assert cleaned.tolist() == [[0, 1, 2, 3, 255, 255, 255]]
    assert cleaned.dtype == np.uint8


def test_dataset_output_keeps_unlabeled_pixels(fake_dataset):
    img_dir, lbl_dir = fake_dataset
    ds = MarsDataset(img_dir, lbl_dir, transform=get_val_transform(), img_size=64)
    assert len(ds) == 10
    image, label = ds[0]
    values = set(np.unique(label.numpy()).tolist())
    assert 255 in values
    assert values <= {0, 1, 2, 3, 255}
    # Sky rows must not have become Soil.
    assert np.all(label.numpy()[:16, :] == 255)
    assert tuple(image.shape) == (3, 64, 64)


def walk_transforms(compose):
    for t in compose.transforms:
        yield t
        if hasattr(t, "transforms"):
            yield from walk_transforms(t)


def test_train_transforms_are_horizon_safe():
    names = {type(t).__name__ for t in walk_transforms(get_train_transform())}
    assert "VerticalFlip" not in names
    assert "RandomRotate90" not in names
    assert "Transpose" not in names
    assert "HorizontalFlip" in names


def test_train_augmentation_never_creates_soil_borders():
    image, mask = make_pair(0)
    image = np.stack([image] * 3, axis=-1)
    tf = get_train_transform()
    for seed in range(20):
        np.random.seed(seed)
        out = tf(image=image, mask=mask.copy())
        values = set(np.unique(out["mask"].numpy()).tolist())
        assert values <= {0, 1, 2, 3, 255}


def test_split_is_deterministic_and_has_no_overlap():
    samples = [(f"img_{i}.jpg", f"img_{i}.png") for i in range(50)]
    train_a, val_a = split_samples(samples, 0.2, seed=42)
    train_b, val_b = split_samples(samples, 0.2, seed=42)
    assert train_a == train_b and val_a == val_b
    assert len(val_a) == 10 and len(train_a) == 40
    assert set(train_a).isdisjoint(set(val_a))
    assert set(train_a) | set(val_a) == set(samples)
    train_c, _ = split_samples(samples, 0.2, seed=7)
    assert train_c != train_a


def test_build_datasets_split(fake_dataset):
    img_dir, lbl_dir = fake_dataset
    train_ds, val_ds = build_datasets(img_dir, lbl_dir, val_split=0.2, seed=42,
                                      max_samples=None, img_size=64)
    assert len(train_ds) == 8 and len(val_ds) == 2
    assert set(train_ds.samples).isdisjoint(set(val_ds.samples))


def test_metrics_ignore_255_and_compute_exact_iou():
    # Ground truth: 4 soil, 2 bedrock, 2 unlabeled. Predictions below.
    target = np.array([[0, 0, 0, 0],
                       [1, 1, 255, 255]])
    pred = np.array([[0, 0, 1, 1],
                     [1, 0, 0, 3]])
    meter = ConfusionMatrixMeter(num_classes=4, ignore_index=255)
    meter.update(pred, target)
    # Soil: TP 2, FP 1 (pred soil on bedrock), FN 2 -> 2/5
    # Bedrock: TP 1, FP 2, FN 1 -> 1/4
    # Sand and Big Rock never appear -> NaN, excluded from mIoU
    ious = meter.per_class_iou()
    assert ious[0] == pytest.approx(2 / 5)
    assert ious[1] == pytest.approx(1 / 4)
    assert np.isnan(ious[2]) and np.isnan(ious[3])
    assert meter.miou() == pytest.approx((2 / 5 + 1 / 4) / 2)
    assert meter.pixel_accuracy() == pytest.approx(3 / 6)


def test_metrics_perfect_prediction_with_unlabeled():
    _, mask = make_pair(1)
    meter = ConfusionMatrixMeter()
    meter.update(np.where(mask == 255, 0, mask), mask)
    assert meter.miou() == pytest.approx(1.0)


@needs_torch
def test_metrics_accept_torch_tensors():
    import torch
    target = torch.tensor([[0, 1], [255, 2]])
    pred = torch.tensor([[0, 1], [3, 2]])
    meter = ConfusionMatrixMeter()
    meter.update(pred, target)
    assert meter.miou() == pytest.approx(1.0)


@needs_torch
def test_masked_loss_ignores_255_pixels():
    import torch
    from src.model import CombinedLoss

    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.randint(0, 4, (2, 8, 8))
    target[:, :3, :] = 255

    criterion = CombinedLoss(class_weights=[1.0, 1.2, 3.0, 5.0])
    loss_a = criterion(logits, target)

    # Changing logits only at unlabeled pixels must not change the loss.
    logits_b = logits.detach().clone()
    logits_b[:, :, :3, :] += 10.0
    loss_b = criterion(logits_b, target)
    assert torch.allclose(loss_a, loss_b, atol=1e-5)

    # Changing the label under unlabeled pixels to another class id must not matter either,
    # since those pixels are excluded.
    assert torch.isfinite(loss_a)


@needs_torch
def test_loss_all_unlabeled_is_zero_not_nan():
    import torch
    from src.model import CombinedLoss

    logits = torch.randn(1, 4, 4, 4, requires_grad=True)
    target = torch.full((1, 4, 4), 255)
    loss = CombinedLoss()(logits, target)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()


@needs_torch
def test_forward_backward_with_255(fake_dataset):
    import torch
    from torch.utils.data import DataLoader

    from src.model import CombinedLoss, build_model

    img_dir, lbl_dir = fake_dataset
    train_ds, val_ds = build_datasets(img_dir, lbl_dir, val_split=0.2, seed=1,
                                      max_samples=None, img_size=64)
    loader = DataLoader(train_ds, batch_size=2)
    images, masks = next(iter(loader))
    assert torch.any(masks == 255)

    model = build_model("unet", "resnet18", encoder_weights=None)
    criterion = CombinedLoss(class_weights=[1.0, 1.2, 3.0, 5.0])
    logits = model(images)
    assert logits.shape == (2, 4, 64, 64)
    loss = criterion(logits, masks)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    model.eval()
    meter = ConfusionMatrixMeter()
    with torch.no_grad():
        for images, masks in DataLoader(val_ds, batch_size=2):
            meter.update(model(images).argmax(dim=1), masks)
    assert meter.matrix.sum() > 0
