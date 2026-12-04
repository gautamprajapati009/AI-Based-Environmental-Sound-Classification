
import librosa
import numpy as np

SAMPLE_RATE = 22050
DURATION = 5
SAMPLES = SAMPLE_RATE * DURATION


def preprocess_audio(audio_file):

    # Load audio as mono at 22050 Hz
    audio, sr = librosa.load(
        audio_file,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Make audio exactly 5 seconds
    if len(audio) < SAMPLES:
        audio = np.pad(
            audio,
            (0, SAMPLES - len(audio))
        )
    else:
        audio = audio[:SAMPLES]

    # Extract Log-Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=64,
        power=2.0
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Prepare input for CNN
    X = log_mel.astype(np.float32)
    X = X[np.newaxis, ..., np.newaxis]



    return audio,X, log_mel
