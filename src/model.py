
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_shape=(13, 216, 1), num_classes=50):

    model = models.Sequential([

        # Input layer
        layers.Input(shape=input_shape),

        # First convolution block
        layers.Conv2D(
            16,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        # Convert feature maps into a vector
        layers.GlobalAveragePooling2D(),

        # Dense classification layer
        layers.Dense(64, activation="relu"),

        # Reduce overfitting
        layers.Dropout(0.3),

        # Output layer
        layers.Dense(num_classes, activation="softmax")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn()

    model.summary()
