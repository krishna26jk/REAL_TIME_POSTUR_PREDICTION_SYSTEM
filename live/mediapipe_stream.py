import cv2
import mediapipe as mp
import numpy as np

from baseline.baseline_model import BaselineModel
from temporal.live_temporal_pipeline import LiveTemporalPipeline


class MediaPipeStream:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose()
        self.hands = mp.solutions.hands.Hands()

        self.baseline = BaselineModel()
        self.baseline.load()

        self.pipeline = LiveTemporalPipeline(self.baseline)

    def compute_neck_angle(self, lm):
        nose = lm[0]
        left = lm[11]
        right = lm[12]

        cx = (left.x + right.x) / 2
        cy = (left.y + right.y) / 2

        return np.degrees(np.arctan2(nose.y - cy, nose.x - cx))

    def compute_shoulder_imbalance(self, lm):
        left = lm[11]
        right = lm[12]

        diff = abs(left.y - right.y)
        return diff if diff > 0.03 else 0.0

    def start(self):
        cap = cv2.VideoCapture(0)
        print("📸 Webcam started (ESC to quit)")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_r = self.pose.process(rgb)
            hand_r = self.hands.process(rgb)

            if pose_r.pose_landmarks:
                lm = pose_r.pose_landmarks.landmark

                angle = self.compute_neck_angle(lm)
                shoulder_imbalance = self.compute_shoulder_imbalance(lm)
                blink = np.random.uniform(10, 25)

                hand_activity = 0
                if hand_r.multi_hand_landmarks:
                    for h in hand_r.multi_hand_landmarks:
                        hand_activity += np.std([p.x for p in h.landmark])

                self.pipeline.update(
                    angle,
                    blink,
                    hand_activity,
                    shoulder_imbalance
                )

                cv2.putText(
                    frame,
                    f"Neck Angle: {angle:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Behavior AI", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        self.pipeline.print_summary()
