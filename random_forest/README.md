# AHCD — Random Forest (Tier B)

CE6101 Machine Learning Engineering | Arabic Handwritten Character Recognition

## Overview

This notebook implements the classical ensemble model in a three-model comparative study of Arabic handwritten character recognition. The task is to classify isolated 32 × 32 grayscale images into 28 Arabic letter classes. Accuracy is the primary metric; macro-F1 is the complementary metric.

The dataset is [AHCD (mloey1/ahcd1)](https://www.kaggle.com/datasets/mloey1/ahcd1), introduced by El-Sawy et al. (2017). Its contents are licensed under [DbCL v1.0](https://opendatacommons.org/licenses/dbcl/1-0/), subject to [ODbL v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Participant consent documentation was not independently verified.

## Files

```text
random\_forest/
├── README.md
├── requirements.txt
├── AHCD\_RandomForest\_Final.ipynb
└── rf\_outputs/
    ├── rf\_ahcd\_model.pkl.gz
    ├── rf\_test\_predictions.csv
    ├── rf\_results.json
    ├── rf\_cv\_search.csv
    └── rf\_val\_per\_class.csv
```

The notebook generates `rf_outputs/` relative to its
working directory. The trained model is hosted separately
on GitHub Releases.

## Setup and execution

1. Open `AHCD\_RandomForest\_Final.ipynb` in Google Colab.
2. Select a CPU runtime (no hardware accelerator required).
3. Use a fresh runtime and select **Runtime → Run all**. The notebook installs pinned dependencies and downloads AHCD automatically using KaggleHub.
4. Keep `RUN\_DEMO = False` for unattended execution. All training, evaluation, export, reload and inference sanity checks run without launching the interactive demo.
5. Download the generated `rf\_outputs/` files before disconnecting the runtime.

The verified environment used Python 3.13.18 and the dependencies listed in `requirements.txt`. The notebook includes the installation and version-check cells. For a separate compatible Python environment, install dependencies with `python -m pip install -r requirements.txt`.

## Methodology

* Remove one all-zero development image; retain the original test set unchanged.
* Use a stratified development split (seed 42): 10,751 training and 2,688 validation images. Refit the selected model on all 13,439 development images.
* Correct image orientation and normalize pixels inside the scikit-learn pipeline.
* Check exact image overlap: zero training–validation duplicates and zero development–test duplicates. Writer independence is not verifiable because writer IDs are unavailable.
* Use GridSearchCV with 12 configurations, three stratified folds and 200 trees per configuration. The final forest uses 500 trees, Gini criterion, max\_depth=20 and max\_features='sqrt'.
* Evaluate the fixed model on 3,360 held-out test images; report percentile bootstrap confidence intervals (1,000 resamples, seed 42).

## Results

|Metric|Result|
|-|-:|
|CV accuracy (mean ± SD)|0.6080 ± 0.0058|
|CV macro-F1 (mean ± SD)|0.6054 ± 0.0060|
|Tuned validation accuracy|67.19%|
|Tuned validation macro-F1|66.96%|
|Test accuracy|71.16%|
|Test accuracy 95% CI|\[69.55%, 72.50%]|
|Test macro-F1|71.01%|
|Test macro-F1 95% CI|\[69.34%, 72.27%]|
|Correct / incorrect test predictions|2,391 / 969|

CV scores refer to the 200-tree search configuration; tuned validation and final test scores refer to the selected 500-tree configuration. The reported scores and confidence intervals were reproduced at the displayed precision in a fresh Colab run.

## Computational cost

|Metric|Final reproducibility run|
|-|-:|
|Hardware|Intel Xeon CPU @ 2.20 GHz, 2 logical CPUs|
|Grid search time|16.98 min|
|Final training time|53.10 s|
|Compressed artifact size|104.72 MB (decimal)|
|Median single-image latency|36.516 ms|
|P95 single-image latency|56.414 ms|
|Batch throughput|933.52 images/s|
|Batch size|256|

Inference measurements include preprocessing and classification. Single-image measurements use one worker; batch measurements use all available workers. Timing excludes warm-up. Costs depend on runtime conditions and should be compared under matched benchmark settings.

## Saved model and demo

The saved artifact includes preprocessing and the classifier,
serialized with cloudpickle and gzip (level 3).

Section 10 successfully loaded the model in a separate
Python process and reproduced all 200 reference predictions
without retraining.

### Model download

The trained Random Forest model is available through
GitHub Releases.

[Download the trained model (104.72 MB)](https://github.com/hananam94-afk/AHCD-ML-Project/releases/download/rf-v1.0.0/rf_ahcd_model.pkl.gz)

After downloading, place `rf_ahcd_model.pkl.gz`
inside the `rf_outputs/` directory.

Only load trusted pickle artifacts.

### Interactive demo

Execute the inference setup in Section 11 after the saved
model is available. Set `RUN_DEMO = True` and run the
Gradio launch cell.

Draw or upload one isolated Arabic letter.
The interface returns the top three predictions and
rejects empty inputs.

Flagging is disabled. The public link is temporary.
Do not upload confidential or personal images.

The interactive interface was tested in an earlier run.
The final fresh run verified inference sanity checks
with interactive launch disabled.

## Exported artifacts

|File|Purpose|
|-|-|
|`rf\_ahcd\_model.pkl.gz`|Trained model and preprocessing pipeline|
|`rf\_test\_predictions.csv`|Test predictions in original sample order (`index`, `y\_true`, `y\_pred`)|
|`rf\_results.json`|Metrics, confidence intervals, benchmark settings and versions|
|`rf\_cv\_search.csv`|Grid search results|
|`rf\_val\_per\_class.csv`|Per-class validation metrics|

For team comparison, align test indices and true labels across models before computing paired significance tests. The statistical comparison, quality-versus-cost plot and deployment recommendation are planned for the shared comparison notebook.

## Limitations and responsible ML

The model exhibits overfitting and confuses visually similar letters, particularly those distinguished by dots. Predicted probabilities are not calibrated. External handwriting performance has not been systematically evaluated. Demographic subgroup evaluation is not possible with the available writer metadata. Section 12 discusses the licence, consent, Saudi PDPL, fairness, security and limitations. The model is intended for isolated-letter recognition and educational demonstration, not document recognition or high-stakes decisions.

## Reference

El-Sawy, A., Loey, M., and El-Bakry, H. (2017). Arabic Handwritten Characters Recognition Using Convolutional Neural Network. *WSEAS Transactions on Computer Research*, 5, 11–19.

