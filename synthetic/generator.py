import numpy as np

class SyntheticBehaviorGenerator:
    def __init__(self, duration_sec=300, fps=10):
        self.duration = duration_sec
        self.fps = fps
        self.t = np.linspace(0, duration_sec, duration_sec * fps)

    def posture_drift(self):
        trend = 0.002 * self.t
        periodic = 2 * np.sin(0.1 * self.t)
        noise = np.random.normal(0, 0.3, len(self.t))
        anomaly = np.zeros_like(self.t)
        anomaly[int(0.7*len(self.t)):int(0.75*len(self.t))] += 6
        recovery = -0.05 * np.maximum(0, self.t - 0.8*self.duration)
        return trend + periodic + noise + anomaly + recovery

    def blink_fatigue(self):
        base = 15 + 4 * np.sin(0.05 * self.t)
        fatigue = 0.01 * self.t
        noise = np.random.normal(0, 1, len(self.t))
        return base + fatigue + noise

    def hand_repetition(self):
        base = 5 * np.sin(0.3 * self.t)
        trend = 0.005 * self.t
        noise = np.random.normal(0, 0.5, len(self.t))
        bursts = np.zeros_like(self.t)
        bursts[200:260] += 6
        return base + trend + noise + bursts

    def micro_movement(self):
        stability = np.random.normal(0, 0.2, len(self.t))
        rigidity = 0.002 * self.t
        return stability - rigidity

    def generate(self):
        return {
            "neck_angle": self.posture_drift(),
            "blink_rate": self.blink_fatigue(),
            "hand_movement": self.hand_repetition(),
            "micro_movement": self.micro_movement()
        }
