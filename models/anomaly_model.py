from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self):
        self.model = IsolationForest(contamination=0.15)
        self.ready = False

    def train(self, X):
        self.model.fit(X)
        self.ready = True

    def score(self, x):
        if not self.ready:
            return 0.0
        return -self.model.decision_function([x])[0]
