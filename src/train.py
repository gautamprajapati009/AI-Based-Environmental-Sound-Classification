
import numpy as np
import tensorflow as tf
from pathlib import Path
from model import build_cnn

# 1. Set project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# 2. Load prepared dataset
data_path = BASE_DIR / "features" / "prepared_dataset.npz"
data = np.load(data_path, allow_pickle=True)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

class_names = data["class_names"]
num_classes = len(class_names)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Number of classes:", num_classes)

# 3. Build CNN model
model = build_cnn(
    input_shape=X_train.shape[1:],
    num_classes=num_classes
)

# 4. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Create model directory
model_dir = BASE_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)

# 6. Define callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(model_dir / "best_logmel.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

# 7. Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=8,
    callbacks=callbacks
)

print("Training completed!")


import matplotlib.pyplot as plt

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.show()


# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.show()

