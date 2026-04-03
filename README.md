# Real-Time Driver Drowsiness + Emotion Monitoring System

This project detects driver drowsiness, yawning, distraction, and stress-related emotional cues from a webcam feed using OpenCV, MediaPipe Face Mesh, and a CNN-based emotion model.

## Features
- Real-time webcam processing in Streamlit
- Eye Aspect Ratio (EAR) based drowsiness detection
- Mouth Aspect Ratio (MAR) based yawn detection
- Simple face-orientation based distraction detection
- Emotion classification using a trainable FER2013 CNN
- Temporal fatigue score from multiple signals
- Alert engine with cooldown
- Session logging to `data/logs.csv`

## Project structure

```bash
.
├── app.py
├── requirements.txt
├── train_emotion_model.py
├── README.md
├── data/
├── model/
└── src/
```

## 1) Create a virtual environment

### Windows
```bash
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train the emotion model

Download FER2013 in folder form and arrange it like:

```bash
fer2013/
  train/
    angry/
    disgust/
    fear/
    happy/
    sad/
    surprise/
    neutral/
  test/
    angry/
    disgust/
    fear/
    happy/
    sad/
    surprise/
    neutral/
```

Then run:

```bash
python train_emotion_model.py --data_dir fer2013 --epochs 20
```

This saves:
- `model/emotion_model.h5`
- `model/labels.json`

## 3) Run the web app

```bash
streamlit run app.py
```

## 4) Notes
- If the emotion model is not trained yet, the app still runs and defaults emotion to `neutral`.
- Thresholds are defined in `src/config.py`.
- Logs are written to `data/logs.csv`.
- Windows alert sound uses `winsound.Beep`; on other OSs the alert is visual-only unless you add a custom sound player.

## 5) Suggested improvements
- Add head-pose estimation with solvePnP
- Add phone-use detection with a YOLO model
- Save session summaries as PDFs
- Move logs to SQLite/PostgreSQL
- Deploy with Streamlit Community Cloud or Render
