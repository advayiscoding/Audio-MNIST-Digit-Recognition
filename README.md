# Audio MNIST Digit Recognition

Classifying spoken digits (0–9) from raw audio using MFCC feature extraction and a Keras neural network.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Processing-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-red)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

## Overview

This project tackles the "Audio MNIST" problem: given a short `.wav` recording of someone speaking a single digit (0 through 9), predict which digit was spoken. It mirrors the classic MNIST image classification task, but the input is a raw audio waveform instead of a pixel grid, so the core challenge is turning sound into a fixed-size numeric representation a neural network can learn from.

The dataset contains 5,000 recordings — 500 examples per digit, spoken by multiple speakers — organized into per-speaker folders.

## Approach

1. **Load audio** with `librosa.load()`, resampling every clip to a consistent sample rate.
2. **Visualize waveforms** in the time domain (`librosa.display.waveshow`) to sanity-check the raw signal for each digit class.
3. **Extract MFCCs** (Mel-Frequency Cepstral Coefficients) via `librosa.feature.mfcc(y, sr, n_mfcc=40)`. MFCCs summarize the spectral shape of an audio clip — the same underlying representation used broadly in speech recognition — and are far more compact than the raw waveform.
4. **Reduce to a fixed-length feature vector** by averaging the 40 MFCC coefficients across time (`np.mean(mfcc.T, axis=0)`), producing one 40-dimensional vector per audio clip.
5. **Visualize MFCC spectrograms** (`librosa.display.specshow`) for each digit to inspect how distinct the spectral patterns look across classes.
6. **Split** the resulting feature dataset into train/test sets (75/25, `sklearn.model_selection.train_test_split`).
7. **Train a fully connected neural network** (Keras `Sequential`) to classify the 40-dimensional MFCC vector into one of 10 digit classes.
8. **Evaluate** with a confusion matrix and `sklearn.metrics.classification_report`.

### Why a dense network instead of a CNN?

The notebook deliberately uses an MLP rather than a convolutional architecture. Because each audio clip is reduced to a single averaged 40-value MFCC vector (not a 2D time-frequency image), there's no spatial/local structure left for convolutions to exploit — a stack of dense layers is the appropriate fit for this feature representation.

### Model architecture

```
Sequential
├── Dense(100, activation='relu', input_shape=(40,))
├── Dense(100, activation='relu')
├── Dense(100, activation='relu')
└── Dense(10, activation='softmax')

Total params: 25,310
Loss: sparse_categorical_crossentropy
Optimizer: adam
Metric: accuracy
```

Trained for 100 epochs with a batch size of 32.

## Dataset

- **Source:** Audio MNIST (spoken digit) dataset, provided as a zip archive of `.wav` files organized into speaker folders (`01`–`10`).
- **Size:** 5,000 recordings total, perfectly balanced with 500 samples per digit (0–9).
- **Split:** 75% train / 25% test (`X_train` shape: `(3750, 40)`).

## Tech Stack

- **Audio processing:** `librosa`, `librosa.display`
- **Deep learning:** `tensorflow.keras` (`Sequential`, `Dense`, `Dropout`, `ModelCheckpoint`)
- **Data handling:** `pandas`, `numpy`
- **Evaluation:** `scikit-learn` (`train_test_split`, `classification_report`, `confusion_matrix`, `LabelBinarizer`)
- **Visualization:** `matplotlib`, `seaborn`
- **Environment:** Google Colab (Drive-mounted dataset), Jupyter Notebook

## Results

The notebook trains the model for 100 epochs and evaluates it on the held-out test set with a confusion matrix and a full classification report. Per the notebook's own analysis of that report, the model achieves strong performance overall, with precision, recall, and F1-score around 99% on most digit classes, and only a small number of misclassifications (e.g., a handful of "0" samples predicted as "2").

*Note: exact per-run metric values depend on re-executing the notebook (the shipped notebook's training/evaluation cell outputs were not persisted in the file), but the architecture, preprocessing pipeline, and evaluation methodology above are exactly as implemented.*

## How to Run

1. Clone the repo and install dependencies:
   ```bash
   pip install librosa tensorflow scikit-learn pandas numpy matplotlib seaborn tqdm
   ```
2. Obtain the Audio MNIST `.wav` dataset (organized into per-speaker folders `01`–`10`, filenames like `digit_speaker_index.wav`).
3. Open `Audio_MNIST_Digit_Recognition.ipynb` in Jupyter or Google Colab.
4. Update the dataset path (the notebook was originally written for Google Colab with the archive stored on Google Drive) to point at your local data directory.
5. Run all cells to extract MFCC features, train the model, and view the confusion matrix / classification report.

## Skills Demonstrated

- Audio signal processing and waveform analysis with `librosa`
- Feature extraction via MFCC (Mel-Frequency Cepstral Coefficients)
- Spectrogram visualization and interpretation
- Tabular feature engineering from unstructured audio data
- Deep learning model design and training with Keras/TensorFlow
- Multi-class classification evaluation (confusion matrix, precision/recall/F1)
- End-to-end ML pipeline construction in a notebook environment
