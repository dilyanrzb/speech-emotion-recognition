# Speech Emotion Recognition

Bachelor’s Computer Science senior team project | 2025–2026

An experimental speech emotion recognition system designed for resource-constrained, on-device inference. The project classifies six emotional categories from short speech recordings and compares classical machine learning with neural networks.

## Overview

- Collected 12,307 labeled speech files from RAVDESS, CREMA-D and TESS for the MLP/SVM experiments.
- Extracted 217-dimensional acoustic feature vectors using MFCCs, chroma, spectral contrast, log-Mel summaries, pitch, energy and zero-crossing rate.
- Trained an RBF-kernel support vector machine (SVM), a multi-layer perceptron (MLP), and a convolutional neural network (CNN).
- Evaluated models using accuracy, precision, recall, F1-score and confusion matrices, including cross-corpus testing on SAVEE.
- Investigated lightweight inference for a Raspberry Pi proof of concept.

## Results

Original saved notebook results; these numbers have not been recomputed for this repository.

| Model | Internal test accuracy | Macro F1 (internal) | External SAVEE accuracy |
|---|---:|---:|---:|
| RBF SVM | 79.94% | 0.816 | Not evaluated |
| MLP | 78.80% | 0.804 | ~31% |
| CNN | ~71% | 0.73 | ~32% |

SVM and MLP use the same stratified file-level 80/10/10 split (9,845 training, 1,231 validation and 1,231 test files). The CNN uses different preprocessing and a separate test set (1,982 examples); its internal score is not a strict like-for-like comparison. SAVEE contains 360 evaluated files. The MLP was selected for the device-oriented prototype, not because it had the highest internal accuracy.

![MLP versus SVM confusion matrices](results/svm_vs_mlp_confusion.png)

![MLP training curves](results/training_curves.png)

See [historical classification reports](results/historical_metrics.txt) and [CNN training results](results/cnn_training_results.txt).

### Limitations and next steps

The internal results use a stratified **file-level** split, not a verified speaker-independent split. Performance on the external SAVEE corpus is substantially lower, indicating weak generalization across datasets and recording conditions. A small private-recording evaluation also yielded approximately 11% accuracy over 62 clips with three represented labels; those recordings are not distributed. Future work should use speaker-disjoint splits, independent validation and more diverse audio.

The project explored Raspberry Pi inference, but this repository contains the training and evaluation pipeline rather than deployment code. Emotion labels are experimental categories, not a reliable or clinically validated measure of a person's emotional state.

## Repository structure

```
01_train_clean.ipynb       # End-to-end training and evaluation
requirements.txt           # Python dependencies
results/                   # Historical evaluation plots and reports
.gitignore                 # Keeps datasets and generated artifacts out of Git
```

## Run locally

Use a Python environment with compatible PyTorch and librosa versions. The historical notebook used Python 3.13; its complete dependency versions were not recorded.

```bash
python -m venv .venv
# Activate the environment before installing dependencies.
pip install -r requirements.txt
jupyter notebook 01_train_clean.ipynb
```

Obtain the datasets from their respective providers, subject to their usage terms. Arrange them in the project root as follows:

```
archive/Actor_01/*.wav
archive/Actor_02/*.wav
...
crema_d/*.wav
tess/TESS Toronto emotional speech set data/<emotion folder>/*.wav
SAVEE/AudioData/<speaker>/*.wav   # optional; can also use SAVEE/<speaker>/
```

Run the notebook cells in order. Training will generate model checkpoints, label encoders, plots and caches locally. Only load serialized artifacts created by your own trusted training run.

## Portfolio edition

The notebook was cleaned to remove saved local directory listings, embedded cell outputs and private-recording evaluation code. External evaluation is optional if the SAVEE dataset is unavailable; the final comparison now uses computed scores instead of a hardcoded CNN test accuracy. The historical results and plots are provided separately. The code has been checked for Python syntax but has not been retrained for this edition.

This is a team academic project. No team members are individually identified. Raw audio, original reports containing personal information, and serialized models are not included.
