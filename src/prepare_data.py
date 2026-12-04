
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# File paths
features_path = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/features/logmel_features.npy"

labels_path = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/features/labels.npy"

csv_path = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/meta/esc50.csv"


# Load extracted features and labels
X = np.load(features_path)
y = np.load(labels_path)

# Load original metadata
df = pd.read_csv(csv_path)

# Recover official fold numbers
folds = df["fold"].to_numpy()

# Verify that metadata and saved labels have matching order
metadata_labels = df["category"].to_numpy()

if not np.array_equal(y, metadata_labels):
    raise ValueError("Labels and metadata are not in the same order!")

if len(X) != len(y) or len(y) != len(folds):
    raise ValueError("Features, labels and folds have different lengths!")

# Encode category names into numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split using official ESC-50 folds
train_idx = np.isin(folds, [1, 2, 3])
val_idx = folds == 4
test_idx = folds == 5

# Prepare CNN input format
X = X.astype(np.float32)
X = X[..., np.newaxis]

# Split the dataset
X_train = X[train_idx]
X_val = X[val_idx]
X_test = X[test_idx]

y_train = y_encoded[train_idx]
y_val = y_encoded[val_idx]
y_test = y_encoded[test_idx]

# Calculate statistics using training data only
mean = np.mean(X_train, axis=(0, 2), keepdims=True)
std = np.std(X_train, axis=(0, 2), keepdims=True)

# Prevent division by zero
std = np.maximum(std, 1e-6)

# Normalize all datasets using training statistics
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# Create datasets
X_train, y_train = X[train_idx], y_encoded[train_idx]
X_val, y_val = X[val_idx], y_encoded[val_idx]
X_test, y_test = X[test_idx], y_encoded[test_idx]

# Save prepared datasets
output_dir = BASE_DIR / "features"
np.savez_compressed(
    output_dir / "prepared_dataset.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    class_names=encoder.classes_
)

print("Dataset preparation completed!")
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)
print("Number of classes:", len(encoder.classes_))
