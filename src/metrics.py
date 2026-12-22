import numpy as np
import torch

from config import Config


class ConfusionMatrixMeter:
    """Accumulates a confusion matrix over batches, skipping ignore_index pixels.

    Rows are ground truth classes, columns are predicted classes.
    """

    def __init__(self, num_classes=Config.NUM_CLASSES, ignore_index=Config.IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds, targets):
        preds = _to_numpy(preds).astype(np.int64).ravel()
        targets = _to_numpy(targets).astype(np.int64).ravel()
        if preds.shape != targets.shape:
            raise ValueError(f"Shape mismatch: preds {preds.shape}, targets {targets.shape}")

        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid]
        targets = targets[valid]
        # Predictions outside the class range should not happen, but guard anyway.
        in_range = (preds >= 0) & (preds < self.num_classes)
        preds = preds[in_range]
        targets = targets[in_range]

        idx = targets * self.num_classes + preds
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def per_class_iou(self):
        """IoU per class. A class with no pixels in truth or prediction gets NaN."""
        tp = np.diag(self.matrix).astype(np.float64)
        fp = self.matrix.sum(axis=0) - tp
        fn = self.matrix.sum(axis=1) - tp
        denom = tp + fp + fn
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1), np.nan)
        return iou

    def miou(self):
        iou = self.per_class_iou()
        if np.all(np.isnan(iou)):
            return float("nan")
        return float(np.nanmean(iou))

    def pixel_accuracy(self):
        total = self.matrix.sum()
        if total == 0:
            return float("nan")
        return float(np.diag(self.matrix).sum() / total)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)
