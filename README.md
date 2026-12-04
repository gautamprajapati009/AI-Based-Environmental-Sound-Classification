# AI-Based Environmental Sound Classification

## Project Overview

This project uses Deep Learning and Convolutional Neural Networks (CNN)
to classify environmental sounds into 50 different categories.

The system extracts Log-Mel Spectrogram features from audio recordings
and uses a trained CNN model to predict the sound category.

## Dataset

- Dataset: ESC-50
- Total Audio Samples: 2,000
- Number of Classes: 50
- Audio Duration: 5 seconds
- Sample Rate: 22,050 Hz
- Audio Format: WAV

## Technologies Used

- Python
- TensorFlow and Keras
- Librosa
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## Model Architecture

- Input: Log-Mel Spectrogram
- Feature Extraction: 64 Mel Frequency Bands
- Model: 2D Convolutional Neural Network
- Output: 50 sound categories
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy

## Model Performance

| Metric            | Result |
|-------------------|-------:|
| Test Accuracy     | 39.25% |
| Test Samples      |    400 |
| Number of Classes |     50 |

## Project Features

- Audio file upload
- Environmental sound classification
- Waveform visualization
- Log-Mel Spectrogram visualization
- Top-5 predictions
- Confidence score display
- Downloadable prediction report

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd Audio_Classification
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app/streamlit_app.py
```

## Dataset Download

ESC-50 dataset:
https://github.com/karolpiczak/ESC-50

Download and extract the dataset into:

```text
dataset/ESC-50/
```

## Future Improvements

- MFCC and Log-Mel model comparison
- Raw waveform classification using 1D CNN
- Real-time microphone recognition
- Model performance optimization
- Improved classification accuracy

## Author

Developed as a Deep Learning project.