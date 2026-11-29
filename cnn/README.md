# Arabic Handwritten Character Recognition (AHCD)

**CE6101 — Machine Learning Engineering | Umm Al-Qura University**

## Overview

This project investigates Arabic handwritten character recognition using three machine learning approaches:

- Logistic Regression (classical baseline)
- Random Forest (classical ensemble)
- Convolutional Neural Network (CNN)

The objective is to achieve at least 90% test accuracy and compare predictive performance, computational cost, and deployment suitability. This README documents the completed CNN experiments; the final comparison with Logistic Regression and Random Forest is pending.

## Dataset and Preprocessing

The [Arabic Handwritten Characters Dataset (AHCD)](https://www.kaggle.com/datasets/mloey1/ahcd1) contains grayscale images of 28 Arabic character classes, each with a resolution of 32 × 32 pixels.

The CNN experiments use the following fixed data split:

| Split | Samples |
|---|---:|
| Training | 10,751 |
| Validation | 2,688 |
| Test | 3,360 |

A shared preprocessing pipeline applies orientation correction and pixel normalization to the range [0, 1]. For the CNN, images are reshaped to `(32, 32, 1)` and class labels are encoded from 0 to 27. Predictions are converted back to the original 1–28 label encoding for cross-model comparison.

Hyperparameter selection uses validation data only. The held-out test set is reserved for final evaluation after model selection.

## CNN Architecture and Hyperparameter Tuning

The baseline CNN contains two convolutional blocks, two max-pooling layers, a fully connected hidden layer, and a 28-class softmax output. Learning curves revealed overfitting, motivating the introduction of dropout and hyperparameter tuning.

An exhaustive grid search evaluated 12 configurations:

| Hyperparameter | Search space | Selected value |
|---|---|---|
| Convolutional filters | (16, 32), (32, 64) | (32, 64) |
| Dropout rate | 0.0, 0.25, 0.5 | 0.5 |
| Learning rate | 0.001, 0.0003 | 0.001 |

The search used Adam, sparse categorical cross-entropy, a batch size of 32, a maximum of 20 epochs per trial, and early stopping with patience of five epochs based on validation accuracy. The selected configuration was trained independently using seeds 42, 123, and 2026. Seed 42 was selected as the final model based on validation accuracy before test evaluation.

## CNN Results

| Seed | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| 42 (selected) | 94.01% | 94.20% | 94.19% |
| 123 | 92.78% | 93.27% | 93.26% |
| 2026 | 93.45% | 92.95% | 92.94% |
| Mean ± sample SD | 93.42% ± 0.61 pp | 93.47% ± 0.65 pp | 93.46% ± 0.65 pp |

The selected CNN achieves **94.20% test accuracy**, with a 95% bootstrap confidence interval of **[93.42%, 94.97%]** (10,000 resamples, assuming independent test examples).

Error analysis includes a confusion matrix and inspection of high-confidence misclassifications. Potential failure modes include visually similar characters, unclear dots, and handwriting variability.

## Computational Performance

| Metric | Result |
|---|---:|
| Trainable parameters | 546,844 |
| Saved model size | 6.30 MiB |
| Training time (mean ± SD across three seeds) | 372.44 ± 4.11 s |
| Single-image inference latency (mean) | 19.02 ms |
| Median inference latency | 16.11 ms |
| P95 inference latency | 37.98 ms |
| Batch size | 32 |
| Mean batch latency | 48.48 ms |
| Batch throughput | 660.03 images/s |

Experiments were conducted in Google Colab on an Intel Xeon CPU @ 2.20 GHz (2 logical CPU cores, 12.67 GiB RAM, no GPU), using Python 3.13.18 and TensorFlow 2.21.0. Inference measurements use preprocessed inputs, 10 warm-up runs, and 100 timed repetitions; they exclude preprocessing and model loading.

## Repository and CNN Artifacts

The following is the intended layout for the CNN files. Extract `CNN_Final_Artifacts.zip` and retain the `cnn_artifacts/` directory structure when uploading.

```text
AHCD-ML-Project/
├── README.md
├── AHCD_CNN.ipynb
├── cnn_artifacts/
│   ├── ahcd_cnn.keras
│   ├── ahcd_preprocessing.joblib
│   ├── ahcd_preprocessing.py
│   └── sample_input.npy
├── cnn_grid_search_results.csv
├── cnn_seed_results.csv
├── cnn_seed_summary.csv
├── cnn_test_results.csv
├── cnn_test_summary.csv
├── cnn_engineering_results.csv
├── cnn_test_predictions.csv
├── cnn_test_probabilities.npy
├── cnn_seed_42.keras
├── cnn_seed_123.keras
└── cnn_seed_2026.keras
```

The shared EDA notebook, other model notebooks, and their corresponding artifacts can be retained alongside these files. The notebook filename above is a suggested name; adjust it if the uploaded notebook has a different name.

## Running the CNN

1. Open `AHCD_CNN.ipynb` in Google Colab.
2. Run the data-loading and shared preprocessing cells, followed by the CNN experiment cells.
3. Review the generated learning curves, evaluation results, and engineering measurements.

The notebook uses `kagglehub` to retrieve AHCD. Required packages include TensorFlow, NumPy, pandas, scikit-learn, Matplotlib, seaborn, joblib, kagglehub, and psutil. The full dependency versions should be pinned in `requirements.txt` using the experiment environment before final submission. End-to-end execution in a fresh Colab runtime remains to be verified.

## Inference with the Saved Model

The saved model and preprocessing pipeline have been successfully reloaded in an independent Python process in the experiment environment. To reproduce inference, open a terminal in the `cnn_artifacts/` directory, with the required dependencies installed, and run:

```python
import numpy as np
import joblib
from tensorflow import keras

pipeline = joblib.load("ahcd_preprocessing.joblib")
model = keras.models.load_model("ahcd_cnn.keras", compile=False)

raw_sample = np.load("sample_input.npy")
processed = pipeline.transform(raw_sample).reshape(-1, 32, 32, 1)

probabilities = model(processed, training=False).numpy()
predictions = np.argmax(probabilities, axis=1) + 1

print("Predicted class:", predictions[0])
print("Confidence:", probabilities[0].max())
```

The example input follows the original AHCD flattened-image representation. Arbitrary user-uploaded images will require appropriate input preparation to match that representation. Only load model and preprocessing artifacts from trusted sources.

## Remaining Project Tasks

- Complete the cross-model performance and quality–cost comparison.
- Verify aligned test predictions and perform statistical significance testing.
- Implement the inference demo.
- Pin dependencies and verify the notebook in a fresh runtime.

## Reference

El-Sawy, A., Loey, M., and El-Bakry, H. (2017). Arabic Handwritten Characters Recognition using Convolutional Neural Network. *WSEAS Transactions on Computer Research*, 5, 11–19.

Dataset: [AHCD on Kaggle](https://www.kaggle.com/datasets/mloey1/ahcd1).
