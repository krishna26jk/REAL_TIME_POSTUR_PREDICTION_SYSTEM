from synthetic.generator import SyntheticBehaviorGenerator
from features.feature_engineering import FeatureEngineer
from baseline.baseline_model import BaselineModel
from temporal.temporal_engine import TemporalEngine

gen = SyntheticBehaviorGenerator()
features_engine = FeatureEngineer()
baseline = BaselineModel()
temporal = TemporalEngine()

feature_samples = []

for _ in range(20):
    data = gen.generate()
    feats = features_engine.extract_features(data)
    feature_samples.append(feats)

baseline.learn(feature_samples)
baseline.save()

test_data = gen.generate()
test_features = features_engine.extract_features(test_data)
deviation = baseline.deviation_score(test_features)

risk = temporal.assess_risk(deviation)
print("Predicted Risk:", risk)
