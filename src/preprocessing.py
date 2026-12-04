
import librosa
import numpy as np
import matplotlib.pyplot as plt
import os

# Dataset audio folder
audio_path = "/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/audio"

# Select one sample audio file
audio_files = os.listdir(audio_path)

file_path = os.path.join(
    audio_path, audio_files[0]
)

# Load audio
audio, sr = librosa.load(
    file_path,
    sr=22050,
    mono=True
)

# Standardize duration to 5 seconds
duration = 5
target_length = sr * duration

if len(audio) < target_length:
    audio = np.pad(
        audio,
        (0, target_length - len(audio))
    )
else:
    audio = audio[:target_length]

# Normalize amplitude
audio = librosa.util.normalize(audio)

print("Audio loaded successfully!")
print("Sampling Rate:", sr)
print("Audio Duration:", len(audio) / sr)
print("Audio Shape:", audio.shape)

# Display waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    audio,
    sr=sr
)

plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()
