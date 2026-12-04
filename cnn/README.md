# Convolutional Neural Network (Tier C)

CE6101 Machine Learning Engineering | Arabic Handwritten Character Recognition

## Overview

This notebook implements a Convolutional Neural Network (CNN) for classifying isolated 32 × 32 grayscale images into 28 Arabic letter classes. Accuracy is the primary evaluation metric, while macro-F1 is the complementary metric.

The dataset is AHCD (`mloey1/ahcd1`), introduced by El-Sawy et al. (2017). Its contents are licensed under DbCL v1.0, subject to ODbL v1.0. Participant consent documentation was not independently verified.

## Files

```text
cnn/
├── README.md
├── 04_AHCD_CNN.ipynb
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

The selected model and its preprocessing pipeline are stored in `cnn_artifacts/`. Models from the three independent training runs are also retained.

## Setup and execution

1. Open `04_AHCD_CNN.ipynb` in Google Colab.
2. Select a CPU runtime (no hardware accelerator required).
3. Run the notebook cells in order. The dataset is downloaded automatically using KaggleHub.
4. Review the baseline model, learning curves, hyperparameter tuning, multi-seed experiments, and final evaluation.
5. Download the generated results and saved artifacts before disconnecting the runtime.

The experimental environment used Python 3.13.18 and TensorFlow 2.21.0. Project dependencies are listed in [requirements.txt](../requirements.txt).

[Open notebook in Google Colab](https://colab.research.google.com/github/hananam94-afk/AHCD-ML-Project/blob/main/cnn/04_AHCD_CNN.ipynb)

## Methodology

- Remove one all-zero development image and retain the original test set unchanged.
- Use a stratified development split (seed 42): 10,751 training and 2,688 validation images.
- Correct image orientation through matrix transposition and normalize pixel values to [0, 1] using the shared preprocessing pipeline.
- Reshape images to `(32, 32, 1)` and encode class labels from 0 to 27.
- Train a baseline CNN and examine its learning curves.
- Perform an exhaustive grid search over 12 hyperparameter configurations.
- Train the selected configuration independently using seeds 42, 123, and 2026.
- Select the final model based on validation accuracy before test evaluation.
- Evaluate performance on 3,360 held-out test images and estimate the accuracy confidence interval using bootstrap resampling with 10,000 repetitions.

### Model architecture

| Layer | Configuration | Output shape | Parameters |
|---|---|---|---:|
| Input | Grayscale | 32 × 32 × 1 | 0 |
| Conv2D | 32 filters, 3 × 3, ReLU | 32 × 32 × 32 | 320 |
| MaxPooling2D | 2 × 2 | 16 × 16 × 32 | 0 |
| Conv2D | 64 filters, 3 × 3, ReLU | 16 × 16 × 64 | 18,496 |
| MaxPooling2D | 2 × 2 | 8 × 8 × 64 | 0 |
| Flatten | — | 4,096 | 0 |
| Dense | 128 neurons, ReLU | 128 | 524,416 |
| Dropout | 0.5 | 128 | 0 |
| Dense | 28 neurons, Softmax | 28 | 3,612 |
| **Total** | | | **546,844** |

### Hyperparameter tuning

| Hyperparameter | Search space | Selected value |
|---|---|---|
| Convolutional filters | (16, 32), (32, 64) | (32, 64) |
| Dropout rate | 0.0, 0.25, 0.5 | 0.5 |
| Learning rate | 0.001, 0.0003 | 0.001 |

The grid search evaluated 12 configurations using the same training and validation subsets. Increasing dropout from 0 to 0.5 improved validation accuracy from 91.59% to 94.01% under the same filter configuration and learning rate.

### Training configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Loss function | Sparse categorical cross-entropy |
| Learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Early stopping monitor | Validation accuracy |
| Patience | 5 epochs |
| Restore best weights | True |
| Data augmentation | No |
| Pretrained weights | No |
| Random seeds | 42, 123, 2026 |

## Results

| Metric | Result |
|---|---:|
| Validation accuracy (mean ± SD) | 93.42% ± 0.61 pp |
| Test accuracy (mean ± SD) | 93.47% ± 0.65 pp |
| Test macro-F1 (mean ± SD) | 93.46% ± 0.65 pp |
| Selected seed | 42 |
| Selected validation accuracy | 94.01% |
| Test accuracy | 94.20% |
| Test accuracy 95% CI | [93.42%, 94.97%] |
| Test macro-F1 | 94.19% |
| Correct / incorrect test predictions | 3,165 / 195 |

### Multi-seed evaluation

| Seed | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| 42 (selected) | 94.01% | 94.20% | 94.19% |
| 123 | 92.78% | 93.27% | 93.26% |
| 2026 | 93.45% | 92.95% | 92.94% |

Seed 42 was selected based on validation accuracy. The relatively small standard deviation across the three runs indicates consistent classification performance under the investigated training settings.

## Computational cost

| Metric | Original CNN experiment |
|---|---|
| Hardware | Intel Xeon CPU @ 2.20 GHz, 2 logical CPUs |
| RAM | 12.67 GiB |
| GPU | None |
| Trainable parameters | 546,844 |
| Training time (mean ± SD) | 372.44 ± 4.11 s |
| Saved model size | 6.30 MiB |
| Mean single-image latency | 19.02 ms |
| Median single-image latency | 16.11 ms |
| P95 single-image latency | 37.98 ms |
| Batch size | 32 |
| Mean batch latency | 48.48 ms |
| Batch throughput | 660.03 images/s |

Inference measurements used preprocessed inputs, 10 warm-up runs, and 100 timed repetitions. Preprocessing and model loading were excluded.

These measurements belong to the original CNN experiment. The final cross-model benchmark uses a separate unified evaluation environment and includes preprocessing. Its results are available in the [comparison directory](../comparison/).

## Saved model and demo

The selected CNN is saved in Keras format alongside its preprocessing pipeline. The saved artifacts allow inference without retraining.

An example inference script can be executed from the `cnn_artifacts/` directory:

```python
import numpy as np
import joblib
from tensorflow import keras

pipeline = joblib.load("ahcd_preprocessing.joblib")

model = keras.models.load_model(
    "ahcd_cnn.keras",
    compile=False
)

raw_sample = np.load("sample_input.npy")

processed = pipeline.transform(raw_sample)
processed = processed.reshape(-1, 32, 32, 1)

probabilities = model(processed, training=False).numpy()
predictions = np.argmax(probabilities, axis=1) + 1

print("Predicted class:", predictions[0])
print("Confidence:", probabilities[0].max())
```

The example assumes that the input follows the original AHCD flattened-image representation. Only load trusted serialized artifacts.

### Interactive demo

The selected CNN is used in the final Gradio application. Users can draw or upload an isolated Arabic character. Additional preprocessing adapts user-generated images to the expected model input.

The interface displays the preprocessed image, predicted character, top three class probabilities, and inference latency.

[Open interactive demo notebook](../demo/AHCD_Demo.ipynb)

The public Gradio link is temporary. Do not upload confidential or personal images.

## Exported artifacts

| File | Purpose |
|---|---|
| `ahcd_cnn.keras` | Selected trained CNN |
| `ahcd_preprocessing.joblib` | Saved preprocessing pipeline |
| `ahcd_preprocessing.py` | Preprocessing functions |
| `sample_input.npy` | Reference input for inference |
| `cnn_grid_search_results.csv` | Hyperparameter tuning results |
| `cnn_seed_results.csv` | Individual training results |
| `cnn_seed_summary.csv` | Multi-seed training summary |
| `cnn_seed_*.keras` | Models from independent training runs |
| `cnn_test_results.csv` | Test evaluation results |
| `cnn_test_summary.csv` | Summary of test performance |
| `cnn_test_predictions.csv` | Test predictions in original sample order |
| `cnn_test_probabilities.npy` | Predicted class probabilities |
| `cnn_engineering_results.csv` | Computational measurements |

Predicted labels are converted back to the original 1–28 encoding for cross-model comparison.

## Model justification and limitations

CNN was selected because convolutional layers explicitly exploit spatial relationships between neighbouring pixels. This architectural property aligns with the EDA findings, which revealed spatial dependencies and structured foreground regions.

The baseline learning curves indicated overfitting. Introducing dropout improved validation performance, while multi-seed evaluation demonstrated relatively stable results across training runs.

Despite achieving 94.20% test accuracy, the model still struggles with visually similar letters, faint or overlapping dots, unusual stroke shapes, and handwriting variability. The low image resolution may also limit the visibility of fine discriminative features.

External handwriting performance has not been systematically evaluated. Prediction probabilities have not been assessed for calibration, and demographic subgroup evaluation is limited by the available writer metadata.

The model is intended for isolated Arabic character recognition and educational demonstration, not connected handwriting recognition, identity verification, or high-stakes decisions.

## Reuse acknowledgement

The CNN experiment uses the team's shared data split and preprocessing pipeline to maintain consistency across the three models.

## Reference

El-Sawy, A., Loey, M., and El-Bakry, H. (2017). Arabic Handwritten Characters Recognition Using Convolutional Neural Network. *WSEAS Transactions on Computer Research*, 5, 11–19.

Dataset: [AHCD on Kaggle](https://www.kaggle.com/datasets/mloey1/ahcd1).
