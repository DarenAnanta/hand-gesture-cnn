# Hand Gesture CNN

A convolutional neural network that classifies **10 hand gestures** from infrared images, trained on the LeapGestRecog dataset, with a real-time webcam demo.

Built as a computer vision project (semester 6) to explore gesture-based human–computer interaction.

---

## Features

- 10-class gesture classification (64×64 grayscale input)
- 4-block CNN with batch normalization, dropout, and on-the-fly augmentation
- Stratified train / validation / test split (70 / 15 / 15)
- Early stopping, best-model checkpointing, and learning-rate reduction on plateau
- Evaluation: classification report, confusion matrix, per-class accuracy, sample predictions
- Real-time prediction from a webcam, with camera switching

## Gestures

| Folder | Label |
|---|---|
| `01_palm` | Telapak (palm) |
| `02_l` | Huruf L (L sign) |
| `03_fist` | Kepalan (fist) |
| `04_fist_moved` | Kepalan Gerak (moving fist) |
| `05_thumb` | Jempol (thumb) |
| `06_index` | Telunjuk (index finger) |
| `07_ok` | Oke (OK sign) |
| `08_palm_moved` | Telapak Gerak (moving palm) |
| `09_c` | Huruf C (C sign) |
| `10_down` | Bawah (down) |

## Project structure

```text
hand-gesture-cnn/
├── src/
│   ├── config.py             # paths, classes, hyperparameters
│   ├── train.py              # load data, train, save model + training plot
│   ├── evaluate.py           # metrics and plots on the held-out test set
│   └── realtime_predict.py   # webcam inference
├── models/
│   ├── gesture_cnn.h5        # trained model
│   ├── X_test.npy            # held-out test images (created by train.py)
│   └── y_test.npy            # held-out test labels
├── dataset/                  # not tracked — see "Dataset"
├── outputs/                  # not tracked — plots are written here
├── requirements.txt
└── setup.sh                  # one-time setup for macOS Apple Silicon
```

## Dataset

[LeapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) — about 20,000 infrared images of 10 gestures from 10 subjects, captured with a Leap Motion Controller.

Download it from Kaggle and extract so that the subject folders sit directly under `dataset/leapGestRecog/`:

```text
dataset/leapGestRecog/
├── 00/
│   ├── 01_palm/
│   ├── 02_l/
│   └── ...
├── 01/
└── ... 09/
```

`train.py` loads every subject folder it finds. Using only `00/` also works, but trains on a single subject.

> T. Mantecón, C.R. del Blanco, F. Jaureguizar, N. García, *"Hand Gesture Recognition using Infrared Imagery Provided by Leap Motion Controller"*, ACIVS 2016.

## Installation

**macOS Apple Silicon** (the environment this project was built on):

```bash
bash setup.sh            # creates venv with Python 3.9, tensorflow-macos and tensorflow-metal
source venv/bin/activate
```

**Other platforms:**

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==2.13.0
```

## Usage

```bash
python src/train.py               # → models/gesture_cnn.h5, outputs/training_plot.png
python src/evaluate.py            # → outputs/confusion_matrix.png, sample_predictions.png, per-class accuracy
python src/realtime_predict.py    # webcam demo
```

Webcam controls: place your hand inside the box in the centre of the frame. Press **Q** to quit, **C** to switch camera. A specific camera can be chosen with `--camera <index>`.

## Configuration

All settings are in `src/config.py`:

| Setting | Default |
|---|---|
| Image size | 64 × 64, 1 channel |
| `EPOCHS` | 35 (maximum) |
| `BATCH_SIZE` | 32 |
| `LEARNING_RATE` | 1e-4 (Adam) |
| `EARLY_STOP_PATIENCE` | 7 |
| `VALIDATION_SPLIT` / `TEST_SPLIT` | 0.15 / 0.15 |

## Limitations

- The dataset is infrared imagery from a Leap Motion sensor. A regular RGB webcam produces very different images, so real-time accuracy is expected to be lower than test-set accuracy.
- Frames are split randomly, so images from the same subject appear in both training and test sets. Test accuracy therefore measures performance on known subjects, not on new people.

## Future work

- Subject-wise split to measure generalisation to unseen users
- Transfer learning (MobileNet, EfficientNet)
- MediaPipe hand tracking to crop the hand before classification
- Packaging as a desktop or web demo

## Author

**Daren Ananta** — [github.com/DarenAnanta](https://github.com/DarenAnanta)
