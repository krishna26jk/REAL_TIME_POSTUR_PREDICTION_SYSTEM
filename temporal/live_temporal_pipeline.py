import time
import numpy as np
from collections import deque

from features.feature_engineering import FeatureEngineer
from temporal.temporal_engine import TemporalEngine
from models.anomaly_model import AnomalyDetector


class LiveTemporalPipeline:
    def __init__(self, baseline):
        self.fe = FeatureEngineer()
        self.temporal = TemporalEngine()
        self.baseline = baseline
        self.anomaly = AnomalyDetector()

        # Sliding windows
        self.win_30 = deque(maxlen=30)
        self.win_60 = deque(maxlen=60)
        self.win_120 = deque(maxlen=120)

        # ✅ Baseline mode ONLY if no baseline exists
        self.baseline_mode = len(self.baseline.stats) == 0
        self.start_time = time.time()
        self.baseline_features = []
        self.feature_history = []

        # Cooldown for alerts
        self.last_alert_time = 0
        self.cooldown_sec = 10

        # Confidence smoothing (EMA)
        self.confidence_ema = 0.0
        self.alpha = 0.15

        # Event duration tracking (seconds ≈ evaluations)
        self.active_risks = {
            "slouch_risk": 0,
            "fatigue_spike": 0,
            "hand_habit": 0,
            "shoulder_imbalance": 0
        }

        self.min_duration = {
            "slouch_risk": 15,
            "fatigue_spike": 20,
            "hand_habit": 10,
            "shoulder_imbalance": 15
        }

        # Event-based summary
        self.summary = {
            "slouch_count": 0,
            "hand_habit_events": 0,
            "fatigue_events": 0,
            "shoulder_imbalance_events": 0
        }

    def update(self, angle, blink, hand, shoulder):
        data = {
            "neck_angle": angle,
            "blink_rate": blink,
            "hand_movement": hand,
            "shoulder_imbalance": shoulder,
            "micro_movement": np.random.normal(0, 0.1)
        }

        self.win_30.append(data)
        self.win_60.append(data)
        self.win_120.append(data)

        if len(self.win_120) == 120:
            self.evaluate()

    def evaluate(self):
        neck = np.array([d["neck_angle"] for d in self.win_120])
        hand = np.array([d["hand_movement"] for d in self.win_120])
        shoulder = np.array([d["shoulder_imbalance"] for d in self.win_120])
        micro = np.array([d["micro_movement"] for d in self.win_120])

        data = {
            "neck_angle": neck,
            "hand_movement": hand,
            "shoulder_imbalance": shoulder,
            "micro_movement": micro
        }

        features = self.fe.extract_features(data)
        self.feature_history.append(list(features.values()))

        # -------- BASELINE LEARNING --------
        if self.baseline_mode:
            self.baseline_features.append(features)
            if time.time() - self.start_time >= 120:
                self.baseline.learn(self.baseline_features)
                self.baseline.save()
                self.baseline_mode = False
                print("✅ Baseline learned (2 minutes)")
            return
        # ----------------------------------

        if len(self.feature_history) == 30:
            self.anomaly.train(self.feature_history)

        deviation = self.baseline.deviation_score(features)
        risks = self.temporal.predict_risks(deviation)

        # 🔑 YOUR IDEA: Gate everything
        any_risk_active = any(risks.values())

        # -------- EVENT DURATION + SUMMARY --------
        if any_risk_active:
            for k in self.active_risks:
                if risks[k]:
                    self.active_risks[k] += 1
                else:
                    if self.active_risks[k] >= self.min_duration[k]:
                        if k == "slouch_risk":
                            self.summary["slouch_count"] += 1
                        elif k == "hand_habit":
                            self.summary["hand_habit_events"] += 1
                        elif k == "fatigue_spike":
                            self.summary["fatigue_events"] += 1
                        elif k == "shoulder_imbalance":
                            self.summary["shoulder_imbalance_events"] += 1
                    self.active_risks[k] = 0
        else:
            # No risk → reset counters safely
            for k in self.active_risks:
                self.active_risks[k] = 0
        # ------------------------------------------

        # -------- CONFIDENCE (SMOOTHED) --------
        raw_conf = np.clip(np.mean(list(deviation.values())) * 20, 0, 100)
        self.confidence_ema = (
            self.alpha * raw_conf + (1 - self.alpha) * self.confidence_ema
        )
        confidence = self.confidence_ema
        # --------------------------------------

        now = time.time()
        if any_risk_active and (now - self.last_alert_time > self.cooldown_sec):
            print("\n⚠️ PREDICTED RISKS")
            print(risks)
            print(f"Confidence: {confidence:.1f}%")
            self.last_alert_time = now

    def print_summary(self):
        print("\n📊 SESSION SUMMARY")
        print(f"Slouch events              : {self.summary['slouch_count']}")
        print(f"Hand-on-face events        : {self.summary['hand_habit_events']}")
        print(f"Fatigue events             : {self.summary['fatigue_events']}")
        print(f"Shoulder imbalance events  : {self.summary['shoulder_imbalance_events']}")

        posture = "GOOD"
        if self.summary["slouch_count"] > 3:
            posture = "MODERATE"
        if self.summary["slouch_count"] > 6:
            posture = "POOR"

        print(f"Overall posture quality    : {posture}")
