
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Audio file location
audio_dir = BASE_DIR /"/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master/audio"

# Select one audio file
audio_files = list(audio_dir.glob("*.wav"))
file_path = audio_files[1]

# Load audio
audio, sr = librosa.load(
    file_path,
    sr=22050,
    mono=True
)

# Display information
print("Audio file:", file_path.name)
print("Sampling rate:", sr)
print("Audio shape:", audio.shape)
print("Duration:", len(audio) / sr, "seconds")

# Plot waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(audio, sr=sr)

plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()


