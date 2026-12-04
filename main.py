# import tensorflow as tf
# import librosa
# import numpy as np
# import pandas as pd
#
# print("Project Environment Ready!")
#
# print("TensorFlow:", tf.__version__)
# print("Librosa:", librosa.__version__)
# print("NumPy:", np.__version__)
# print("Pandas:", pd.__version__)

import numpy as np

data = np.load("features/prepared_dataset.npz")

print("Available keys:", data.files)

X_train = data["X_train"]

print("Training shape:", X_train.shape)
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())
print("Mean:", X_train.mean())
print("Standard deviation:", X_train.std())