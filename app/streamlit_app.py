import pandas as pd
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
from audio_utils import preprocess_audio

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "/home/gp/PycharmProjects/Audio_Classification/models/best_logmel.keras"
DATA_PATH = BASE_DIR / "/home/gp/PycharmProjects/Audio_Classification/features/prepared_dataset.npz"


st.set_page_config(
    page_title="AI Sound Classification",
    page_icon="🎧",
    layout="wide"
)

st.sidebar.title("🎧 About This Project")

st.sidebar.write("""
### AI-Based Sound Classification

This application uses a Convolutional Neural Network (CNN)
to identify environmental sounds from audio recordings.

### Dataset
- ESC-50
- 2,000 audio recordings
- 50 sound categories

### Technology
- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Matplotlib
- Streamlit

### Model
- Log-Mel Spectrogram
- 2D CNN
- 22,050 Hz sample rate
- 5-second audio input
""")

st.sidebar.divider()

st.sidebar.caption(
    "Developed as a Deep Learning project."
)

st.sidebar.divider()
st.sidebar.subheader("📊 Model Performance")

st.sidebar.metric("Test Accuracy", "39.25%")
st.sidebar.metric("Test Samples", "400")
st.sidebar.metric("Sound Categories", "50")

st.sidebar.caption(
    "Performance measured on the ESC-50 test fold."
)


@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(MODEL_PATH)

    data = np.load(DATA_PATH, allow_pickle=True)

    class_names = data["class_names"]

    return model, class_names


model, class_names  = load_resources()


st.title("🎧 AI-Based Sound Classification")

st.write(
    "Upload an audio recording and let our "
    "deep learning model identify the sound."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Classify Sound"):

        try:
            audio, X, log_mel = preprocess_audio(
                uploaded_file
            )
            st.subheader("Audio Information")

            duration = len(audio) / 22050
            max_amplitude = np.max(np.abs(audio))
            rms = np.sqrt(np.mean(audio ** 2))

            col1, col2, col3 = st.columns(3)

            col1.metric("Duration", f"{duration:.2f} sec")
            col2.metric("Sample Rate", "22,050 Hz")
            col3.metric("RMS Amplitude", f"{rms:.4f}")

            st.write(f"Maximum Amplitude: {max_amplitude:.4f}")
            st.write(f"Model Input Shape: {X.shape}")


            predictions = model.predict(X, verbose=0)[0]

            predicted_index = np.argmax(predictions)
            predicted_class = class_names[predicted_index]
            confidence = predictions[predicted_index] * 100

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Sound: {predicted_class}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )


            top_indices = np.argsort(predictions)[-5:][::-1]

            st.subheader("Top 5 Predictions")

            for index in top_indices:

                sound = class_names[index]
                confidence = float(predictions[index])

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.write(f"**{sound}**")
                    st.progress(confidence)

                with col2:
                    st.write(f"{confidence * 100:.2f}%")

            # Create prediction report
            report = pd.DataFrame({
                "Sound Class": [class_names[i] for i in top_indices],
                "Confidence (%)": [
                    round(float(predictions[i]) * 100, 2)
                    for i in top_indices
                ]
            })

            csv_data = report.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction Report",
                data=csv_data,
                file_name="sound_prediction_report.csv",
                mime="text/csv"
            )
            # Waveform
            st.subheader("Audio Waveform")

            fig, ax = plt.subplots(figsize=(12, 3))
            ax.plot(np.arange(len(audio)) / 22050, audio)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Audio Waveform")

            st.pyplot(fig)
            plt.close(fig)

            # Log-Mel visualization
            st.subheader("Log-Mel Spectrogram")

            fig, ax = plt.subplots(figsize=(12, 4))

            img = ax.imshow(
                log_mel,
                origin="lower",
                aspect="auto",
                cmap="magma"
            )

            ax.set_xlabel("Time Frames")
            ax.set_ylabel("Mel Frequency Bands")

            fig.colorbar(img, ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        except Exception as e:
            st.error(f"Error processing audio: {e}")
