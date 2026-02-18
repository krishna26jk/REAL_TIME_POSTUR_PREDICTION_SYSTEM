import numpy as np
from scipy.stats import entropy

class FeatureEngineer:

    def drift_acceleration(self, signal):
        vel = np.gradient(signal)
        acc = np.gradient(vel)
        return float(np.mean(acc))

    def stability_index(self, signal):
        return float(1 / (np.std(signal) + 1e-6))

    def fatigue_score(self, signal):
        return float(np.trapezoid(np.abs(signal)))

    def movement_entropy(self, signal):
        hist, _ = np.histogram(signal, bins=20, density=True)
        return float(entropy(hist + 1e-6))

    def posture_confidence(self, signal):
        return float(max(0, 1 - np.var(signal)))

    def trend_slope(self, signal):
        x = np.arange(len(signal))
        return float(np.polyfit(x, signal, 1)[0])

    def imbalance_trend(self, signal):
        return float(np.mean(np.gradient(signal)))

    def extract_features(self, data):
        return {
            # 🔑 ABSOLUTE posture (used for slouch)
            "neck_angle_mean": float(abs(np.mean(data["neck_angle"]))),

            # supporting features
            "neck_slope": self.trend_slope(data["neck_angle"]),
            "stability": self.stability_index(data["neck_angle"]),
            "fatigue": self.fatigue_score(data["neck_angle"]),
            "confidence": self.posture_confidence(data["neck_angle"]),
            "entropy": self.movement_entropy(data["micro_movement"]),
            "hand_entropy": self.movement_entropy(data["hand_movement"]),
            "shoulder_trend": self.imbalance_trend(data["shoulder_imbalance"])
        }
