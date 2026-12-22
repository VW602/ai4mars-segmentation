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

The default settings match the run reported in Results: batch size 12, 40 epochs, learning rate 3e-4 with AdamW and a cosine schedule, up to 4,000 images.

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
results/             training log from the run in Results
docs/figures/        training curves, confusion matrix and prediction examples
```

## Notes on the labels and augmentations

AI4Mars masks use 255 for pixels with no label. That covers the sky, parts of the rover, and terrain farther than 30 meters, which is a large part of many images. Those pixels are kept as 255 and ignored by both the loss and the metrics (`ignore_index=255`). Any unexpected mask value is also treated as unlabeled instead of being turned into a class.

The training augmentations are limited to changes that make sense for a rover camera: horizontal flips, small rotations (up to 10 degrees), small scaling, and mild brightness and contrast changes. Vertical flips and 90 degree rotations are not used, since they would put the sky at the bottom. Pixels that appear at the edges after a rotation or scale are filled with 255 in the mask so they are ignored.

## Results

I trained a U-Net with a ResNet50 encoder (ImageNet weights) on 4,000 labeled images, split into 3,200 for training and 800 for validation (20% validation split, seed 42). The run used batch size 12, 40 epochs and a starting learning rate of 3e-4 with AdamW and a cosine schedule. It ran on Apple MPS on a MacBook Pro with an M5 Pro and took 61.2 min.

```bash
python -m src.train --epochs 40 --batch-size 12 --max-samples 4000 --device mps
```

The best checkpoint by validation mIoU was saved at epoch 37. The table below is from that checkpoint, evaluated on all 800 validation images. The per-epoch numbers are in [results/training_log.csv](results/training_log.csv).

| Class | Share of labeled val pixels | IoU (epoch 37) |
| --- | ---: | ---: |
| Soil | 70.67% | 0.9619 |
| Bedrock | 23.63% | 0.9072 |
| Sand | 5.00% | 0.8349 |
| Big Rock | 0.70% | 0.6274 |
| **Mean IoU** | | **0.8329** |

Overall pixel accuracy on the validation split is 0.9687.

![Training and validation loss, and validation IoU per class and mIoU over 40 epochs](docs/figures/training_curves.png)

Training loss kept going down to the end, while validation loss stopped improving around epoch 23 and stayed between about 0.31 and 0.34 after that. Validation mIoU was noisy in the first half of training, mostly because of Sand and Big Rock, and leveled off around 0.83 in the last epochs. The gap between train and validation loss suggests some overfitting, so longer training alone probably would not help much.

![Row-normalized confusion matrix on the validation split](docs/figures/confusion_matrix.png)

### Where the model makes mistakes

Big Rock is the weakest class, with an IoU of 0.6274, and it is also the rarest: 0.70% of the labeled validation pixels. Of the pixels labeled Big Rock, 81.60% were predicted correctly, 12.06% were predicted as Bedrock (24.3k pixels) and 5.36% as Soil (10.8k pixels). The other way around, 43.8k Bedrock pixels were predicted as Big Rock, which is more than the 24.3k Big Rock pixels that went to Bedrock. So the model confuses Big Rock and Bedrock in both directions.

Bedrock and Soil also get mixed up along their boundaries. 4.89% of Bedrock pixels (331.2k) were predicted as Soil, and 1.09% of Soil pixels (219.7k) were predicted as Bedrock. Sand is mostly confused with Soil: 9.41% of Sand pixels (134.8k) were predicted as Soil.

### Prediction examples

These four images come from the 800-image validation split. The sand-rich and bedrock-rich examples were picked by their ground truth masks alone. The multi-class (Soil, Sand and Big Rock) and big rock examples were selected from the validation split for clear class coverage and clean framing without sky artifacts.

Multi-class scene (Soil, Sand and Big Rock), `NLA_402736862EDR_F0050104NCAM00449M1.JPG` (mIoU 0.8965, Big Rock IoU 0.9012):

![Multi-class validation example](docs/figures/pred_multi_class.png)

Sand-rich scene, `NLB_444369971EDR_F0260184NCAM00354M1.JPG`:

![Sand-rich validation example](docs/figures/pred_sand_rich.png)

Bedrock-rich scene, `NLA_411876699EDR_F0052182NCAM00311M1.JPG`:

![Bedrock-rich validation example](docs/figures/pred_bedrock_rich.png)

Big rock scene (Soil and Big Rock), `NLA_401317063EDR_F0042002NCAM00431M1.JPG` (mIoU 0.9103, Big Rock IoU 0.8271):

![Big rock validation example](docs/figures/pred_big_rock.png)

A few things stand out in these figures. The prediction panel labels every pixel, including areas left unlabeled (gray) in the ground truth, such as the rover wheel and far terrain. Those pixels are ignored by the metrics. In the multi-class example, the two rock clusters and the sand sheet are separated cleanly, though an unlabeled area above the left rock cluster is predicted as Bedrock. In the sand-rich example, the unlabeled rover wheel at the bottom is predicted as Sand. In the bedrock-rich example, there is a small Soil patch in the bottom right corner that is not in the ground truth. In the big rock example, the boulder stands out cleanly against the Soil around it.

### Next steps

- Train on all labeled images (about 16k) instead of 4,000.
- Try `deeplabv3plus` and a 512x512 input size, which may help with the small Big Rock regions.
- Evaluate the model on the expert test labels in `msl/labels/test/`, which were not used here.

## License

The code is under the MIT License. The AI4Mars dataset has its own terms on Kaggle.
