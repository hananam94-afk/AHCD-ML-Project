
import numpy as np
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline


def correct_orientation(X):
    X = np.asarray(X)
    return X.reshape(-1, 32, 32).transpose(0, 2, 1).reshape(-1, 1024)


def normalize_pixels(X):
    return X.astype(np.float32) / 255.0


def build_preprocessing_pipeline():
    return Pipeline([
        ("orientation", FunctionTransformer(correct_orientation)),
        ("normalization", FunctionTransformer(normalize_pixels))
    ])
