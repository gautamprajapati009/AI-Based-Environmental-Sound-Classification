
import librosa
import numpy as np
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset paths
audio_dir = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/audio"
csv_path = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/meta/esc50.csv"

# Output directory
output_dir = BASE_DIR / "features"
output_dir.mkdir(exist_ok=True)

# Read metadata
df = pd.read_csv(csv_path)

X = []
y = []

# Extract MFCC from every audio file
for _, row in df.iterrows():

    file_path = audio_dir / row["filename"]

    audio, sr = librosa.load(
        file_path,
        sr=22050,
        mono=True,
        duration=5
    )

    # Ensure 5-second length
    target_length = 22050 * 5

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    X.append(mfcc)
    y.append(row["category"])

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

# Save features and labels
np.save(output_dir / "mfcc_features.npy", X)
np.save(output_dir / "labels.npy", y)

print("Feature extraction completed!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of audio files:", len(X))
