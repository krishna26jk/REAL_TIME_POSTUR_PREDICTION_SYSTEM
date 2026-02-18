<<<<<<< HEAD
# Real-Time Posture & Behavioral Risk Prediction System

This project implements a **real-time, offline AI system** that monitors posture and behavioral patterns using a webcam and predicts potential risks such as slouching, fatigue, and repetitive hand habits.

The system is designed around **temporal intelligence**, not frame-level detection, and complies with the provided AI task specifications.

---

## 🚀 Features

- Real-time webcam-based posture monitoring
- Personalized baseline learning (2-minute calibration)
- Temporal risk prediction using sliding windows
- Predictive behavioral risk detection:
  - Slouch risk
  - Fatigue spike
  - Repetitive hand habit
  - Shoulder imbalance
- Confidence-based alerting
- Event clustering & cooldown logic
- Offline CSV analytics logging (Section 8)
- Fully local execution (no cloud / no API calls)

---

## 🧠 System Architecture

Webcam (MediaPipe)
↓
Derived Signals (No raw landmarks stored)
↓
Temporal Windows (30s / 60s / 120s)
↓
Feature Engineering
↓
Baseline Deviation Scoring
↓
Risk Prediction Engine




---

## 📊 Behavioral Risks Predicted

| Risk Type | Description |
|---------|-------------|
| Slouch Risk | Sustained forward neck posture |
| Fatigue Spike | Cumulative strain + reduced variability |
| Hand Habit | Repetitive hand-to-face behavior |
| Shoulder Imbalance | Sustained left–right asymmetry |


---

## ▶️ How to Run

### 1. Create virtual environment (optional)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "from live.mediapipe_stream import MediaPipeStream; MediaPipeStream().start()"

Sit normally for 2 minutes to learn baseline

Press ESC to stop

View session summary in terminal


=======
# AI_TASK_5
>>>>>>> 2ea367c90167760a7b647458bfe3c73a0282bf26
