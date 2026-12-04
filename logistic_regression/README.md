# AHCD — Logistic Regression (Tier A, Baseline)

CE6101 Machine Learning Engineering | Arabic Handwritten Character Recognition

## Overview

This notebook implements the linear baseline in a three-model comparative study of Arabic handwritten character recognition. The task is to classify isolated 32 × 32 grayscale images into 28 Arabic letter classes. Accuracy is the primary metric; macro-F1 is the complementary metric.

The dataset is AHCD (`mloey1/ahcd1`), introduced by El-Sawy et al. (2017). Its contents are licensed under DbCL v1.0, subject to ODbL v1.0. Participant consent documentation was not independently verified.

## Files

```
logistic_regression/
├── README.md
├── requirements.txt
├── AHCD_LogisticRegression_Final.ipynb
└── lr_outputs/
    ├── lr_ahcd_model.pkl.gz
    ├── lr_test_predictions.csv
    ├── lr_results.json
    ├── lr_cv_search.csv
    └── lr_val_per_class.csv
```

The notebook generates `lr_outputs/` relative to its working directory. The trained model is small (0.22 MB) and is stored directly in the repository.

## Setup and execution

1. Open `AHCD_LogisticRegression_Final.ipynb` in Google Colab.
2. Select a CPU runtime (no hardware accelerator required).
3. Run the first cell (pinned installs), then use **Runtime → Restart session and run all**. The notebook downloads AHCD automatically using KaggleHub.
4. Keep `RUN_DEMO = False` for unattended execution. All training, evaluation, export, reload and inference sanity checks run without launching the interactive demo.
5. Download the generated `lr_outputs/` files before disconnecting the runtime.

The verified environment used Python 3.13.18 and the dependencies listed in `requirements.txt`. For a separate compatible Python environment, install dependencies with `python -m pip install -r requirements.txt`.

## Methodology

- Remove one all-zero development image; retain the original test set unchanged.
- Use a stratified development split (seed 42): 10,751 training and 2,688 validation images. Refit the selected model on all 13,439 development images.
- Correct image orientation and normalize pixels inside the scikit-learn pipeline.
- Check exact image overlap: zero training–validation duplicates and zero development–test duplicates. Writer independence is not verifiable because writer IDs are unavailable.
- Use GridSearchCV over `C` ∈ {0.001, 0.01, 0.1, 1, 10} with three stratified folds (L2 penalty, lbfgs solver, `max_iter` = 2000). The final model uses `C` = 0.1 and converged in 77 iterations.
- Evaluate the fixed model on 3,360 held-out test images; report percentile bootstrap confidence intervals (1,000 resamples, seed 42).

## Results

| Metric | Result |
|---|---|
| CV accuracy (mean ± SD) | 0.3853 ± 0.0074 |
| CV macro-F1 (mean ± SD) | 0.3814 ± 0.0068 |
| Untuned validation accuracy (C = 1) | 38.65% |
| Tuned validation accuracy | 41.22% |
| Tuned validation macro-F1 | 40.83% |
| Test accuracy | 41.82% |
| Test accuracy 95% CI | [40.15%, 43.45%] |
| Test macro-F1 | 41.37% |
| Test macro-F1 95% CI | [39.65%, 42.85%] |
| Correct / incorrect test predictions | 1,405 / 1,955 |

All metrics were reproduced exactly in a second run with **Restart session and run all**.

## Computational cost

| Metric | Final reproducibility run |
|---|---|
| Hardware | Intel Xeon CPU @ 2.20 GHz, 2 logical CPUs |
| Grid search time | 1.75 min |
| Final training time | 18.64 s |
| Compressed artifact size | 0.22 MB (decimal) |
| Median single-image latency | 0.730 ms |
| P95 single-image latency | 0.956 ms |
| Batch throughput | 75,140 images/s |
| Batch size | 256 |

Inference measurements include preprocessing and classification. Timing excludes warm-up. Costs depend on runtime conditions and should be compared under matched benchmark settings.

## Saved model and demo

The saved artifact includes preprocessing and the classifier, serialized with cloudpickle and gzip (level 3). Section 10 loaded the model in a separate Python process and reproduced all 200 reference predictions without retraining.

Only load trusted pickle artifacts.

### Interactive demo

Run Section 11, set `RUN_DEMO = True`, and run the Gradio launch cell. Draw or upload one isolated Arabic letter. The interface returns the top three predictions and rejects empty inputs.

The demo was tested once: on a hand-drawn ب, the correct letter was in the top 3 but not first (س 45%, ب 26%, ص 9%), and an empty input showed an error message. Flagging is disabled. The public link is temporary. Do not upload confidential or personal images.

## Exported artifacts

| File | Purpose |
|---|---|
| `lr_ahcd_model.pkl.gz` | Trained model and preprocessing pipeline |
| `lr_test_predictions.csv` | Test predictions in original sample order (`index`, `y_true`, `y_pred`) |
| `lr_results.json` | Metrics, confidence intervals, benchmark settings and versions |
| `lr_cv_search.csv` | Grid search results |
| `lr_val_per_class.csv` | Per-class validation metrics |

For team comparison, align test indices and true labels across models before computing paired significance tests. The statistical comparison, quality-versus-cost plot and deployment recommendation are planned for the shared comparison notebook.

## Model justification and limitations

Logistic Regression is the simplest reasonable model: it sets the minimum accuracy and cost that the more complex models must beat. It is fast, very small, and interpretable through per-letter weight maps.

The model **underfits**: training accuracy (≈ 54%) and CV accuracy (≈ 39%) converge at a low level, because the decision boundaries are linear in pixel space and every pixel is tied to a fixed position. It confuses letters that differ only in dots (ط/ظ, د/ذ, ت/ث, ر/ز), small or off-centre letters, and makes confident wrong predictions (probabilities are not calibrated). External handwriting performance has not been systematically evaluated, and demographic subgroup evaluation is not possible with the available writer metadata. Section 12 discusses the licence, consent, Saudi PDPL, fairness, security and limitations. The model is intended for isolated-letter recognition and educational demonstration, not document recognition or high-stakes decisions.

## Reuse acknowledgement

The notebook structure, shared preprocessing, benchmark protocol and demo image-preparation code follow the team's Random Forest notebook (`random_forest/AHCD_RandomForest_TireB.ipynb`) so that all models are documented and measured in the same way.

## Reference

El-Sawy, A., Loey, M., and El-Bakry, H. (2017). Arabic Handwritten Characters Recognition Using Convolutional Neural Network. *WSEAS Transactions on Computer Research*, 5, 11–19.
