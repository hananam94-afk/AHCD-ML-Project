# AHCD — Model Comparison (LR vs RF vs CNN)

CE6101 Machine Learning Engineering | Arabic Handwritten Character Recognition

## Overview

`AHCD_Models_Comparison.ipynb` compares the three final models on the official AHCD test set (3,360 images). **No model is retrained.** The notebook loads the three saved models (Logistic Regression, Random Forest and CNN) **in the same runtime**, checks that each one reproduces 100% of its exported test predictions, and then evaluates them under the same conditions:

- **Quality:** accuracy, macro precision, macro recall and macro-F1, with 95% percentile bootstrap confidence intervals (1,000 resamples, seed 42, the same resampled images for all models).
- **Significance:** exact McNemar tests with Holm correction, and paired bootstrap confidence intervals of the accuracy differences.
- **Inference cost:** measured in one CPU session with one thread, preprocessing included and warm-up excluded: 200 single-image predictions (median and P95 latency) and 20 batches of 256 images (median throughput). The same test images are used for every model, and the model order is randomised.
- **Error analysis:** confusion matrices, per-class recall, most frequent confusions and misclassified examples.

Training times are taken from each model's own results file; they are reported for reference and were not re-measured.

## Files

```
comparison/
├── README.md
├── AHCD_Models_Comparison.ipynb
├── comparison_outputs/
│   ├── model_comparison.csv          # all metrics in one table
│   ├── quality_metrics.csv           # accuracy, precision, recall, F1 and CIs
│   ├── paired_tests.csv              # McNemar + Holm + paired bootstrap
│   ├── same_runtime_inference.csv    # size, latency, throughput
│   ├── historical_training_cost.csv  # reported training times
│   ├── single_latency_trials.csv     # every single-image timing
│   ├── batch_throughput_trials.csv   # every batch timing
│   ├── benchmark_sample_indices.npz  # test images used for timing
│   ├── benchmark_environment.json    # hardware, versions, file hashes
│   ├── per_class_recall.csv
│   ├── top_confusions.csv
│   ├── *_confusion.csv               # one confusion matrix per model
│   ├── interpretation.txt
│   └── figures/
│       ├── test_accuracy.png
│       ├── accuracy_vs_latency.png
│       ├── accuracy_vs_size.png
│       ├── p95_latency.png
│       ├── throughput.png
│       ├── confusion_matrices.png
│       └── misclassified_samples.png
```

## How to run

1. Open `AHCD_Models_Comparison.ipynb` in Google Colab with a **CPU runtime**.
2. Run **Runtime → Run all**. The notebook clones this repository, downloads the AHCD test set with KaggleHub and the trained Random Forest model from the repository release (`rf-v1.0.0`), and writes all outputs (tables and figures) to a new folder, `comparison/comparison_outputs_final/`, so the stored results are not overwritten. The exported results of the run used in the report are stored in `comparison/comparison_outputs/`, listed above.

## Results (test set, 3,360 images)

| Metric | Logistic Regression | Random Forest | CNN |
|---|---:|---:|---:|
| Validation accuracy | 41.22% | 67.19% | 94.01% |
| **Test accuracy** | 41.82% | 71.16% | **94.20%** |
| Test accuracy 95% CI | [40.15%, 43.45%] | [69.55%, 72.50%] | [93.39%, 94.97%] |
| Test macro-precision | 41.53% | 72.01% | 94.27% |
| Test macro-F1 | 41.37% | 71.01% | 94.19% |
| Correct / wrong | 1,405 / 1,955 | 2,391 / 969 | 3,165 / 195 |

### Statistical significance

| Comparison | Only A correct / only B correct | Exact p (Holm) | Accuracy difference [95% CI] |
|---|---:|---:|---:|
| CNN vs Random Forest | 825 / 51 | 7.2 × 10⁻¹⁸¹ | +23.0 pp [21.7, 24.6] |
| CNN vs Logistic Regression | 1,778 / 18 | < 10⁻³⁰⁰ | +52.4 pp [50.7, 54.1] |
| Random Forest vs Logistic Regression | 1,090 / 104 | 1.6 × 10⁻²⁰⁷ | +29.3 pp [27.6, 31.1] |

All differences are significant at α = 0.05 after Holm correction.

## Computational cost (same runtime)

Hardware: AMD EPYC 7B12, 2 logical CPUs, 1 thread requested (Google Colab, no GPU).

| Metric | Logistic Regression | Random Forest | CNN |
|---|---:|---:|---:|
| Model size on disk (decimal MB) | 0.22 | 104.72 | 6.60 |
| Single-image latency, median / P95 | 0.81 / 0.96 ms | 24.84 / 29.53 ms | 7.79 / 8.94 ms |
| Batch throughput, median (batch 256) | 116,407 img/s | 3,166 img/s | 2,101 img/s |
| Training time (reported) | 18.6 s | 51.4 s | 372.4 s (mean per seed) |

## Key findings

- **The CNN is the most accurate model** by a large and statistically significant margin (94.2% vs 71.2% and 41.8%).
- Against the Random Forest, the CNN is about **3.2× faster per image** and about **16× smaller**; the Random Forest has a higher batch throughput on one thread.
- Logistic Regression is the cheapest model on every cost measure, but at 41.8% accuracy it is not usable.
- All models confuse letters that differ mainly in their dots (for example ت/ث, ذ/د, ز/ر), but the CNN makes far fewer of these errors.

## Recommendation

Deploy the **CNN**: it gives the highest accuracy, and its latency (under 10 ms per image on one CPU thread) and size (6.6 MB) are acceptable for a CPU service. Main risks: dot-only confusions, uncalibrated confidence scores, and untested performance on writers outside AHCD.

## Limitations

- Training times come from the original model experiments, which used different procedures and sessions, so they are not directly comparable.
- Bootstrap intervals and McNemar tests are computed per image; writer-level dependence cannot be modelled without writer IDs.
- File size on disk is not runtime memory use, and the one-thread CPU benchmark does not show performance on other hardware or the maximum achievable throughput.
