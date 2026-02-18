import json
import os
import numpy as np


class BaselineModel:
    def __init__(self, path="data/baseline_stats.json"):
        self.path = path
        self.stats = {}

    def learn(self, feature_list):
        self.stats = {}

        for key in feature_list[0]:
            values = np.array([f[key] for f in feature_list])
            self.stats[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values) + 1e-6)
            }

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.stats, f, indent=2)

    def load(self):
        if not os.path.exists(self.path):
            self.stats = {}
            return False

        with open(self.path, "r") as f:
            self.stats = json.load(f)

        return True

    def deviation_score(self, features):
        deviations = {}

        for k, v in features.items():
            # ✅ SAFE: if new feature wasn't in baseline
            if k not in self.stats:
                deviations[k] = 0.0
                continue

            mean = self.stats[k]["mean"]
            std = self.stats[k]["std"]
            deviations[k] = abs(v - mean) / std

        return deviations
