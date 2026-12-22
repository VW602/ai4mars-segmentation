import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config

ARCHITECTURES = {
    "unet": smp.Unet,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


def build_model(arch=Config.ARCH, encoder_name=Config.ENCODER,
                encoder_weights=Config.ENCODER_WEIGHTS, classes=Config.NUM_CLASSES,
                in_channels=3):
    arch = arch.lower()
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}. Options: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[arch](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


class DiceLoss(nn.Module):
    """Multi-class soft Dice loss that skips pixels marked with ignore_index."""

    def __init__(self, num_classes=Config.NUM_CLASSES, ignore_index=Config.IGNORE_INDEX,
                 smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, target):
        target = target.long()
        valid = target != self.ignore_index

        probs = torch.softmax(logits, dim=1)
        # one_hot cannot take 255, so put a placeholder in ignored pixels and zero them out after.
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        one_hot = F.one_hot(safe_target, num_classes=self.num_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1).float()
        probs = probs * valid
        one_hot = one_hot * valid

        intersection = (probs * one_hot).sum(dim=(0, 2, 3))
        denominator = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """ce_weight * CrossEntropy + dice_weight * Dice, both ignoring ignore_index."""

    def __init__(self, class_weights=None, num_classes=Config.NUM_CLASSES,
                 ignore_index=Config.IGNORE_INDEX, ce_weight=Config.CE_WEIGHT,
                 dice_weight=Config.DICE_WEIGHT):
        super().__init__()
        weight = None
        if class_weights is not None:
            weight = torch.as_tensor(class_weights, dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        target = target.long()
        if not torch.any(target != self.ignore_index):
            # Whole batch is unlabeled. CrossEntropy would return NaN, so return 0.
            return logits.sum() * 0.0
        return self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)
