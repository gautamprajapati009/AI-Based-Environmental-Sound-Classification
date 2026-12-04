
import pandas as pd
import os

# Dataset path
dataset_path = "/home/gp/PycharmProjects/Audio_Classification/dataset/ESC-50-master"

audio_path = os.path.join(dataset_path, "audio")
csv_path = os.path.join(dataset_path, "meta", "esc50.csv")

# Load metadata
df = pd.read_csv(csv_path)

print("Total audio samples:", len(df))
print("Total categories:", df["category"].nunique())

print("\nCategories:")
print(df["category"].unique())

print("\nSamples per category:")
print(df["category"].value_counts())

print("\nActual audio files:", len(os.listdir(audio_path)))
