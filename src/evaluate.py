
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Set project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# 2. Load prepared dataset
data_path = BASE_DIR / "features" / "prepared_dataset.npz"
data = np.load(data_path, allow_pickle=True)

X_test = data["X_test"]
y_test = data["y_test"]
class_names = data["class_names"]

print("Testing data:", X_test.shape)

# 3. Load trained model
model_path = BASE_DIR / "models" / "best_logmel.keras"
model = tf.keras.models.load_model(model_path)

# 4. Predict test samples
predictions = model.predict(X_test)

# Convert probabilities into class indices
y_pred = np.argmax(predictions, axis=1)

# 5. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", accuracy)

# 6. Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

# 7. Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(class_names))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(18, 18))

display.plot(
    ax=ax,
    xticks_rotation="vertical",
    cmap="Blues",
    colorbar=False
)

plt.title("ESC-50 CNN Confusion Matrix")
plt.tight_layout()

# Save confusion matrix
output_path = BASE_DIR / "models" / "confusion_matrix.png"
plt.savefig(output_path, dpi=200)

plt.show()

print("\nEvaluation completed!")
print("Confusion matrix saved at:", output_path)
