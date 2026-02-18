class TemporalEngine:
    def predict_risks(self, deviation):
        return {
            # ✅ SLOUCH (FINAL, CORRECT)
            # Absolute forward posture, NOT trend-based
            "slouch_risk": deviation["neck_angle_mean"] > 12,

            # ✅ FATIGUE (already correct)
            # Sustained strain + low movement
            "fatigue_spike": (
                deviation["fatigue"] > 3.0 and deviation["stability"] < 1.2
            ),

            # Hand-face repetitive behavior
            "hand_habit": deviation["hand_entropy"] > 3,

            # Reduced overall movement
            "low_variability": deviation["stability"] < 1,

            # Shoulder imbalance only if very strong & sustained
            "shoulder_imbalance": deviation["shoulder_trend"] > 9
        }
