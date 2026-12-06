# AHCD-ML-Project
Arabic Handwritten Character Recognition using Machine Learning

This project compares three machine learning models for recognizing 28 isolated handwritten Arabic characters: Logistic Regression (Tier A), Random Forest (Tier B), and a Convolutional Neural Network (Tier C). The comparison considers classification quality, statistical significance, and computational efficiency. CNN is recommended for deployment and is used in the final interactive recognition demo.

## Project Video

[Watch the project presentation and demonstration on Google Drive](https://drive.google.com/file/d/1Qc8seBFtmpYFzfmoP68MaHJ72qQUL3q1/view?usp=sharing)

## Dataset

- Source: [Arabic Handwritten Characters Dataset (AHCD), Kaggle](https://www.kaggle.com/datasets/mloey1/ahcd1).
- 16,800 grayscale images (32 × 32 pixels), 28 classes, and 60 writers.
- One blank development image was removed, leaving 13,439 development samples (10,751 training and 2,688 validation) and 3,360 official test samples.
- Shared preprocessing corrects image orientation and normalizes pixel intensities to [0, 1]. The official test set is reserved for final evaluation.
- Dataset licensing: DbCL v1.0 and ODbL v1.0, as documented for AHCD. Refer to the dataset page for applicable terms.


## Repository structure

| Location | Description |
|---|---|
| [`eda/AHCD_EDA.ipynb`](eda/AHCD_EDA.ipynb) | Exploratory data analysis, cleaning, preprocessing and data splitting |
| [`logistic_regression/`](logistic_regression/) | LR training, tuning, evaluation and saved artifacts |
| [`random_forest/`](random_forest/) | RF training, tuning and evaluation |
| [`cnn/`](cnn/) | CNN training, tuning, three-seed experiments and saved artifacts |
| [`comparison/`](comparison/) | Unified evaluation notebook, statistical tests and computational benchmark |
| [`src/`](src/) | Shared source modules |
| [`data/`](data/) | Data-related project files |
| [`demo/AHCD_Demo.ipynb`](demo/AHCD_Demo.ipynb) | Interactive recognition application |
| [`report/`](report/) | Final project report (PDF) |
| [`requirements.txt`](requirements.txt) | Python dependencies and recorded version pins |


## Setup and execution

Google Colab with a CPU runtime is the recommended environment. The final comparison used Python 3.13.18, an AMD EPYC 7B12 CPU with two logical CPUs, and a single-thread configuration. No GPU is required for inference.

1. Open the desired notebook from this repository in [Google Colab](https://colab.research.google.com/).
2. Select a CPU runtime (**Runtime → Change runtime type → CPU**, or no hardware accelerator).
3. Start a fresh session and run the notebook's setup cells, which obtain the repository, required data and model artifacts. Use the pinned dependencies below if configuring the environment separately.
4. Select **Runtime → Run all** to execute the notebook in order. For model training, follow the order below. For inference-only evaluation, use the saved artifacts without retraining.

To obtain the repository and install dependencies in a separate Python environment:

```bash
git clone https://github.com/hananam94-afk/AHCD-ML-Project.git
cd AHCD-ML-Project
python -m pip install -r requirements.txt
```

In Colab, use `%pip install -r /content/AHCD-ML-Project/requirements.txt` after cloning the repository and before importing the libraries, if needed. Restart the runtime if Colab requests it after dependency installation. Core dependency pins reflect the recorded comparison and demo environments; other supporting packages are listed without verified version pins.

### Recommended notebook order


1. Run [`eda/AHCD_EDA.ipynb`](eda/AHCD_EDA.ipynb) to reproduce data exploration and the shared split.
2. Run the training notebooks in [`logistic_regression/`](logistic_regression/), [`random_forest/`](random_forest/) and [`cnn/`](cnn/). The three models can be trained independently after the data split is prepared.
3. Run the final model comparison notebook in [`comparison/`](comparison/) to reload all trained models, verify predictions, evaluate the official test set and benchmark inference under the same CPU conditions.
4. Run [`demo/AHCD_Demo.ipynb`](https://colab.research.google.com/github/hananam94-afk/AHCD-ML-Project/blob/main/demo/AHCD_Demo.ipynb) to launch the interactive application. The final demo uses CNN only.

The dataset is downloaded programmatically using KaggleHub (`mloey1/ahcd1`). Training code is retained in the model notebooks. The comparison and demo use saved models, so repeating the training experiments is not necessary for inference.


## Saved model artifacts

| Artifact | Location |
|---|---|
| Logistic Regression | [`lr_ahcd_model.pkl.gz`](logistic_regression/lr_outputs/lr_ahcd_model.pkl.gz) |
| Random Forest | [GitHub release: rf-v1.0.0](https://github.com/hananam94-afk/AHCD-ML-Project/releases/tag/rf-v1.0.0) |
| CNN | [`ahcd_cnn.keras`](cnn/cnn_artifacts/ahcd_cnn.keras) |
| CNN preprocessing pipeline | [`ahcd_preprocessing.joblib`](cnn/cnn_artifacts/ahcd_preprocessing.joblib) |
| Preprocessing module | [`ahcd_preprocessing.py`](cnn/cnn_artifacts/ahcd_preprocessing.py) |


## Final results

The following results are from running on the official 3,360-image test set.

| Metric | LR | RF | CNN |
|---|---:|---:|---:|
| Test accuracy (%) | 41.82 | 71.16 | **94.20** |
| Accuracy 95% CI (%) | [40.15, 43.45] | [69.55, 72.50] | [93.39, 94.97] |
| Macro-F1 (%) | 41.37 | 71.01 | **94.19** |
| Training time (s) | 18.64 | 51.38 | 372.44 |
| Saved model size (MB) | 0.223 | 104.718 | 6.602 |
| Median single-image latency (ms) | 0.813 | 24.839 | 7.788 |
| P95 single-image latency (ms) | 0.965 | 29.531 | 8.937 |
| Median batch throughput (images/s) | 116,407 | 3,166 | 2,101 |

The comparison uses 1,000 bootstrap resamples, paired McNemar tests with Holm correction, 200 single-image latency measurements and 20 batch repetitions (256 images per batch). Inference timings include preprocessing and exclude model loading and warm-up. Training times are historical measurements from the original training notebooks: final fitting for LR and RF and mean per seed for CNN. Saved model size refers to the serialized artifact on disk, not runtime memory. Timing measurements may vary between Colab sessions.

CNN achieved the highest recognition accuracy while requiring less storage and lower single-image latency than RF. LR was substantially faster in batch inference but achieved the lowest recognition accuracy.

## Interactive demo

The final CNN application uses Gradio. Users can draw or upload a single Arabic character. External inputs are converted to grayscale, checked for blank content, cropped, resized, centred and transformed to the expected 32 × 32 model input. The interface displays the preprocessed image, predicted character, top-three class probabilities and model inference latency.

**Live demo:** <https://d826355e6331a78063.gradio.live/> (temporary Gradio share link, valid for up to one week while the Colab session is running).

If the link has expired, open the [demo notebook in Colab](https://colab.research.google.com/github/hananam94-afk/AHCD-ML-Project/blob/main/demo/AHCD_Demo.ipynb), run its cells and open the newly generated Gradio URL.

## Reproducibility and limitations

- Fixed split and benchmark seed: 42; CNN training seeds: 42, 123 and 2026.
- Stratified three-fold cross-validation for LR and RF; fixed validation split for CNN tuning.
- The final benchmark records hardware, software versions, model and test-data hashes, sample indices and raw timing measurements.
- AHCD contains isolated characters, not words or connected handwriting. Performance on demographic subgroups and real-world images has not been systematically evaluated. Do not upload signatures or sensitive personal documents.




## Reference

A. El-Sawy, M. Loey, and H. El-Bakry, “Arabic handwritten characters recognition using convolutional neural network,” *WSEAS Transactions on Computer Research*, vol. 5, pp. 11–19, 2017.
