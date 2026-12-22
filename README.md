# AI4Mars terrain segmentation

Semantic segmentation of Mars rover images from the [AI4Mars dataset](https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars). For each pixel the model predicts one of four terrain classes: Soil, Bedrock, Sand or Big Rock. The model is a U-Net with a ResNet50 encoder from `segmentation_models_pytorch`, trained with a mix of weighted cross entropy and Dice loss.

The dataset is heavily imbalanced. Soil covers most of the labeled pixels, and Big Rock is rare, so the model leans toward the majority class. The class weights in the loss help a bit, but this is still the main weakness to keep in mind.

## Dataset setup

1. Download the AI4Mars dataset from Kaggle (the merged 0.1 release).
2. Unzip it into `data/` so the folders look like this:

```
data/ai4mars-dataset-merged-0.1/
  msl/
    images/edr/      rover images (.JPG)
    labels/train/    crowdsourced training masks (.png)
    labels/test/     expert test masks (.png)
```

Images and masks share the same file name and differ only in the extension. If you keep the dataset somewhere else, point `AI4MARS_DATA` at the folder:

```bash
export AI4MARS_DATA=/path/to/ai4mars-dataset-merged-0.1
```

The dataset is not included in this repo.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python -m src.train
```

Useful flags: `--epochs`, `--batch-size`, `--lr`, `--val-split`, `--seed`, `--max-samples`, `--encoder`, `--arch` (`unet` or `deeplabv3plus`), `--device` (`auto`, `cuda`, `mps`, `cpu`). Run `python -m src.train --help` for the full list.

Defaults follow my earlier ResNet50 run: batch size 12, 40 epochs, learning rate 3e-4 with AdamW and a cosine schedule, up to 4000 images.

The images are split into train and validation sets (80/20 by default, seeded so the split is repeatable). Every epoch prints the training loss, validation loss, IoU for each class and validation mIoU. The best checkpoint by validation mIoU goes to `checkpoints/best_model.pth`, and per-epoch numbers are written to `checkpoints/training_log.csv`.

The device is picked automatically: CUDA, then Apple MPS, then CPU.

## Predict

```bash
python -m src.predict --num-images 4
python -m src.predict --image path/to/image.JPG
```

By default predictions come from the validation split, rebuilt with the seed and split ratio saved in the checkpoint. Figures are saved to `outputs/predictions/` and show the image, ground truth, prediction and an overlay, with a class legend. With `--image` you can pass any photo, and add `--label` if you have its mask.

## Tests

```bash
python -m pytest tests
```

The tests use small synthetic images and masks, so they run without the dataset.

## Project layout

```
config.py            paths, classes, hyperparameters
src/dataset.py       loading, label cleanup, train/val split, augmentations
src/model.py         model builder and masked CrossEntropy + Dice loss
src/metrics.py       confusion matrix, per-class IoU and mIoU
src/train.py         training loop with validation
src/predict.py       inference and figures
tests/               unit tests
```

## Notes on the labels and augmentations

AI4Mars masks use 255 for pixels with no label. That covers the sky, parts of the rover, and terrain farther than 30 meters, which is a large part of many images. Those pixels are kept as 255 and ignored by both the loss and the metrics (`ignore_index=255`). Any unexpected mask value is also treated as unlabeled instead of being turned into a class.

The training augmentations are limited to changes that make sense for a rover camera: horizontal flips, small rotations (up to 10 degrees), small scaling, and mild brightness and contrast changes. Vertical flips and 90 degree rotations are not used, since they would put the sky at the bottom. Pixels that appear at the edges after a rotation or scale are filled with 255 in the mask so they are ignored.

## Results

I have not retrained the model with this version of the code yet, so there are no validation numbers here. The next step is a full training run and adding the per-class IoU and mIoU from that run, plus a few prediction figures.

## License

The code is under the MIT License. The AI4Mars dataset has its own terms on Kaggle.
