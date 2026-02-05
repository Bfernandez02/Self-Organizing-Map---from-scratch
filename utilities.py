import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def normalize_zscore(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return (X - mean) / (std + 1e-8)


def process_dataset(file_name, test_size, normalize=True, fill_method="mean"):
    """
    Loads dataset, handles missing/invalid values, and optionally normalizes.
    Args:
        file_name: Path to the dataset file
        test_size: Proportion of the dataset to include in the test split
        normalize: Whether to apply z-score normalization
        fill_method: Method to fill missing values ("mean" or "median")
    """

    # Load the dataset
    data = pd.read_csv(file_name, skiprows=1, header=None, sep=r'\s+', engine="python")

    # Clean invalid characters in label column
    data.iloc[:, 0] = pd.to_numeric(data.iloc[:, 0], errors='coerce')

    data = data.dropna(subset=[0])

    y = data.iloc[:, 0].astype(int).values
    X = data.iloc[:, 1:].astype(float)

    # Handle missing values
    if fill_method == "mean":
        X = X.fillna(X.mean())
    elif fill_method == "median":
        X = X.fillna(X.median())

    X = X.values

    # Normalize features
    if normalize:
        X = normalize_zscore(X)

    # Split or return all data for training
    if test_size is None:
        X_train, X_test, y_train, y_test = X, np.array([]), y, np.array([])
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=10
        )

    return X_train, X_test, y_train, y_test


def normalize_data(X_train, X_test):
    """
    Normalize data using z-score normalization (mean=0, std=1).
    Uses training set statistics to normalize both train and test.

    Args:
        X_train: Training features
        X_test: Test features

    Returns:
        X_train_norm: Normalized training features
        X_test_norm: Normalized test features
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    # Avoid division by zero
    std[std == 0] = 1

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    return X_train_norm, X_test_norm


def export_csv(activations, path):
    """Exports activation matrix to a CSV file at the specified path."""
    out = []
    rows, cols = activations.shape
    for i in range(rows):
        for j in range(cols):
            out.append({"x": i, "y": j, "activation": float(activations[i, j])})
    pd.DataFrame(out).to_csv(path, index=False)


def export_heatmap(heatmap, path, title=None):
    """Exports heatmap as an image file at the specified path."""
    plt.figure(figsize=(6, 5))
    if title:
        plt.title(title)
    plt.imshow(heatmap, origin="lower", cmap='RdBu_r', vmin=0, vmax=1)
    plt.colorbar(label="activation")
    plt.xlabel("x (grid column)")
    plt.ylabel("y (grid row)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
