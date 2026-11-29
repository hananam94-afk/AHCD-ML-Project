# AHCD — Model Comparison (LR vs RF vs CNN)

CE6101 Machine Learning Engineering | Arabic Handwritten Character Recognition

## Overview

This notebook compares the three final models on the same held-out AHCD test set (3,360 images) using the prediction and result files each model exported to this repository. **No model is retrained**, and no file in `logistic_regression/`, `random_forest/` or `cnn/` is modified.

To compare the models on equal terms, all confidence intervals are recomputed with the team protocol (percentile bootstrap, 1,000 resamples, seed 42), and the CNN's inference cost is re-measured with the same protocol as the other models (Colab CPU, preprocessing included, warm-up excluded, 200 single-image runs, batch 256 × 5). Before timing, the reloaded CNN reproduced 100% of its exported test predictions.

## Files

```
comparison/
├── README.md
├── 05_AHCD_Model_Comparison.ipynb
└── comparison_outputs/
    ├── main_comparison.csv
    ├── mcnemar_tests.csv
    ├── accuracy_differences.csv
    ├── cost_comparison.csv
    ├── per_class_f1.csv
    ├── dot_family_accuracy.csv
    ├── comparison_summary.json
    └── figures/
        ├── tradeoff.png
        ├── per_class_f1.png
        └── hard_examples.png
```

## Setup and execution

1. Open `05_AHCD_Model_Comparison.ipynb` in Google Colab with a **CPU runtime**.
2. The repository is private: add a GitHub personal access token with `repo` read access as a Colab secret named `GITHUB_TOKEN` (key icon in the left sidebar) and enable notebook access. The notebook clones the repository read-only.
3. Run **Runtime → Run all** (about 2–4 minutes). Outputs are written to `comparison_outputs/`.

## Results (test set, 3,360 images)

| Metric | Logistic Regression | Random Forest | CNN |
|---|---:|---:|---:|
| Validation accuracy | 41.22% | 67.19% | 94.01% |
| **Test accuracy** | 41.82% | 71.16% | **94.20%** |
| Test accuracy 95% CI | [40.15%, 43.45%] | [69.55%, 72.50%] | [93.39%, 94.97%] |
| Test macro-F1 | 41.37% | 71.01% | 94.19% |
| Correct / wrong | 1,405 / 1,955 | 2,391 / 969 | 3,165 / 195 |

CNN over three seeds (42, 123, 2026): 93.47% ± 0.65 pp test accuracy (mean ± sample SD).

### Statistical significance

| Comparison | McNemar b / c | Exact p (Holm) | Accuracy difference [95% CI] |
|---|---:|---:|---:|
| CNN vs Random Forest | 825 / 51 | 7.2 × 10⁻¹⁸¹ | +23.0 pp [21.7, 24.6] |
| CNN vs Logistic Regression | 1,778 / 18 | < 10⁻³⁰⁰ | +52.4 pp [50.7, 54.1] |
| Random Forest vs Logistic Regression | 1,090 / 104 | 1.6 × 10⁻²⁰⁷ | +29.4 pp [27.6, 31.1] |

All differences are significant at α = 0.05 after Holm correction.

## Computational cost

| Metric | Logistic Regression | Random Forest | CNN |
|---|---:|---:|---:|
| Training time | 18.6 s | 51.4 s | 372.4 s (mean per seed) |
| Model size on disk (decimal MB) | 0.22 | 104.72 | 6.60 |
| Single-image latency, median / P95 | 0.73 / 0.96 ms | 31.9 / 37.7 ms | 9.9 / 11.7 ms |
| Batch throughput (batch 256) | 75,140 img/s | 1,560 img/s | 1,569 img/s |

Hardware: Intel Xeon CPU @ 2.20 GHz, 2 logical CPUs (Google Colab, no GPU). LR and RF costs come from their own result files (same protocol and hardware type, earlier sessions); the CNN was re-measured in this notebook.

## Key findings

- **The CNN dominates the Random Forest** in the quality-versus-cost trade-off: 23 points more accurate, about 3.2× faster per image and about 16× smaller, with similar batch throughput.
- Logistic Regression is the cheapest model but, at 41.8% accuracy, it is not usable.
- All models find letters that differ only in dots hardest (ت/ث, ح/خ, ف/ق); the CNN gains most on these families (e.g. ج/ح/خ: 25% → 66% → 92%).
- 142 test images are misclassified by all three models (73% of the CNN's errors), often with missing, merged or misplaced dots; some may be mislabelled.

## Recommendation

Deploy the **CNN**. Main risks: dot-only confusions, uncalibrated confidence scores, and untested performance on writers outside AHCD (adults aged 19–40, mostly right-handed). Return the top-3 letters, route low-confidence predictions to human review, and monitor input and confidence drift.

## Limitations

- LR and RF latencies were measured in earlier Colab sessions on the same hardware type, not in the same session as the CNN.
- Training time is not strictly comparable: LR and RF report the final fit on 13,439 images; the CNN reports the mean per seed.
- Writer independence between splits cannot be verified (no writer IDs).
