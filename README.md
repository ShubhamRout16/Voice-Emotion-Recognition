# Speech Emotion Recognition Using CNN and SVM on the RAVDESS Dataset

**Detects 8 human emotions from speech audio using pretrained CNN and SVM models trained on the RAVDESS dataset.**

---

## Original Notebook Evaluation Results

The pretrained models in `models/` are preserved from the original evaluation in `notebooks/SER_Training.ipynb` (recorded in `artifacts/model_comparison.json`):

| Model | Accuracy | F1 Weighted | ROC-AUC (Macro OvR) |
|-------|:--------:|:-----------:|:-------------------:|
| **CNN** | **89.58%** | **0.8964** | 0.9894 |
| **SVM** | **89.58%** | 0.8949 | **0.9926** |

- CNN and SVM tied at **89.58%** accuracy on the original notebook test split.
- CNN achieved the higher weighted F1-score (`0.8964`), while SVM achieved the higher macro ROC-AUC (`0.9926`).

> Note: TensorFlow is required locally to load `models/cnn.keras`. On environments without TensorFlow (such as Streamlit Cloud), `models/svm.pkl` runs without TensorFlow.

---

## Emotions Detected

`angry` · `calm` · `disgust` · `fearful` · `happy` · `neutral` · `sad` · `surprised`

---

## Architecture

```text
Raw Audio (.wav / .mp3 / .ogg / .flac)
      |
      v
Preprocessing
  - Resampling to 22050 Hz (mono, max 4s)
  - Silence trimming (top_db=25)
  - Spectral noise gating (1.5x noise floor)
      |
      |-------------------------------|
      v                               v
Flat Features (315-dim)        2D MFCC Tensor (40 x 128)
  MFCC (mean + std, delta,        40 MFCC coefficients padded
  delta2), Mel Spectrogram,       or truncated to 128 frames
  Chroma, ZCR, RMS,
  Spectral Contrast, Tonnetz
      |                               |
      v                               v
SVM Pipeline (svm.pkl)         CNN (cnn.keras)
  StandardScaler                  3x Conv2D + BatchNorm + Pool/GAP
  PCA (95% variance)              Dense(256) + Softmax(8)
  SVC (RBF kernel)
```

---

## Project Structure

```text
speech-emotion-recognition-main/
├── app.py                              <- Streamlit web application (CNN & SVM)
├── models/
│   ├── cnn.keras                       <- Pretrained CNN model
│   └── svm.pkl                         <- Pretrained SVM pipeline
├── artifacts/
│   ├── model_comparison.json           <- Original notebook metrics (CNN & SVM)
│   ├── processed/
│   │   └── label_map.pkl               <- 8-class emotion label mapping
│   └── plots/
│       ├── cnn_training.png            <- CNN training accuracy/loss curves
│       ├── emotion_distribution.png    <- Dataset class distribution
│       └── performance_comparison.png  <- CNN vs SVM comparison chart
├── notebooks/
│   └── SER_Training.ipynb              <- Original training notebook (preserved)
├── requirements.txt
└── packages.txt                        <- System deps for Linux/Streamlit Cloud
```

---

## Run Locally

```bash
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

To enable the **CNN** model (`models/cnn.keras`), install TensorFlow (supported on Python 3.9–3.12):

```bash
pip install tensorflow        # Linux / Windows / Intel Mac
pip install tensorflow-macos  # Apple Silicon Mac
```

Launch the Streamlit app (pretrained models are already included — no training needed):

```bash
python3 -m streamlit run app.py
```

Open `http://localhost:8501`.

---

## Audio Features (SVM Pipeline — 315 Dimensions)

| Feature | Dimensions | Description |
|---------|:----------:|-------------|
| MFCC mean + std | 80 | Mel-frequency cepstral coefficients (40 mean + 40 std) |
| MFCC delta | 40 | First-order derivatives (velocity) |
| MFCC delta2 | 40 | Second-order derivatives (acceleration) |
| Mel Spectrogram | 128 | Log-power mel spectrogram (mean per bin) |
| Chroma | 12 | Pitch class profile |
| ZCR | 1 | Zero-crossing rate |
| RMS Energy | 1 | Loudness |
| Spectral Contrast | 7 | Spectral valley-to-peak ratio |
| Tonnetz | 6 | Tonal centroid features (harmonic component) |
| **Total** | **315** | Standardized and reduced via PCA (95% variance) |
