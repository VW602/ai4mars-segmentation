import os

import torch


def get_device():
    """Pick CUDA first, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Config:
    # Paths. Override the dataset root with the AI4MARS_DATA env var if needed.
    BASE_PATH = os.environ.get("AI4MARS_DATA", "data/ai4mars-dataset-merged-0.1")
    IMG_DIR = f"{BASE_PATH}/msl/images/edr"
    LBL_DIR = f"{BASE_PATH}/msl/labels/train"
    CHECKPOINT_DIR = "checkpoints"
    OUTPUT_DIR = "outputs"

    # Model
    ARCH = "unet"            # "unet" or "deeplabv3plus"
    ENCODER = "resnet50"
    ENCODER_WEIGHTS = "imagenet"
    NUM_CLASSES = 4          # 0 = Soil, 1 = Bedrock, 2 = Sand, 3 = Big Rock
    IMG_SIZE = 256

    # AI4Mars marks unlabeled pixels (sky, rover parts, far terrain) with 255.
    # They are kept as 255 and ignored by the loss and the metrics.
    IGNORE_INDEX = 255

    # Training
    BATCH_SIZE = 12
    EPOCHS = 40
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 1e-4
    MAX_SAMPLES = 4000       # cap on the number of images to use, None for all
    VAL_SPLIT = 0.2
    SEED = 42
    NUM_WORKERS = 0

    # Loss: 0.5 * weighted CrossEntropy + 0.5 * Dice
    CE_WEIGHT = 0.5
    DICE_WEIGHT = 0.5
    CLASS_WEIGHTS = [1.0, 1.2, 3.0, 5.0]

    # Classes
    CLASS_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]
