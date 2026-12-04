#
# import librosa
# import librosa.display
# import matplotlib.pyplot as plt
# from pathlib import Path
# import numpy as np
#
# # Project directory
# BASE_DIR = Path(__file__).resolve().parents[1]
#
# # Audio directory
# audio_dir = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/audio"
#
# # Select audio file
# audio_files = list(audio_dir.glob("*.wav"))
#
# if not audio_files:
#     raise FileNotFoundError("No audio files found!")
#
# file_path = audio_files[0]
#
# # Load audio
# audio, sr = librosa.load(file_path, sr=22050, mono=True)
#
# # Extract MFCC
# mfcc = librosa.feature.mfcc(
#     y=audio,
#     sr=sr,
#     n_mfcc=13
# )
#
# # Display information
# print("Audio file:", file_path.name)
# print("Sampling rate:", sr)
# print("Audio shape:", audio.shape)
# print("MFCC shape:", mfcc.shape)
#
# # Visualize MFCC
# plt.figure(figsize=(12, 5))
#
# librosa.display.specshow(
#     mfcc,
#     sr=sr,
#     x_axis="time"
# )
#
# plt.colorbar()
# plt.title("MFCC Features")
# plt.xlabel("Time")
# plt.ylabel("MFCC Coefficients")
#
# plt.tight_layout()
# plt.show()




import librosa
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

audio_dir = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/audio"
csv_path = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/meta/esc50.csv"

output_dir = BASE_DIR / "features"
output_dir.mkdir(exist_ok=True)

df = pd.read_csv(csv_path)

X = []
y = []

for _, row in df.iterrows():

    file_path = audio_dir / row["filename"]

    audio, sr = librosa.load(
        file_path,
        sr=22050,
        mono=True,
        duration=5
    )

    target_length = 22050 * 5

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    # Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=64,
        power=2.0
    )

    # Convert power values into decibels
    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    X.append(log_mel)
    y.append(row["category"])

X = np.array(X, dtype=np.float32)
y = np.array(y)

np.save(output_dir / "logmel_features.npy", X)
np.save(output_dir / "labels.npy", y)

print("Log-Mel extraction completed!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of audio files:", len(X))
