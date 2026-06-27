import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def __init__(self, config):
        self.iso_forest = IsolationForest(
            contamination=config["ml"]["anomaly"]["contamination"],
            n_estimators=config["ml"]["anomaly"]["n_estimators"],
            random_state=42
        )

    def detect(self, rules_df):
        print("Running Isolation Forest for Anomaly Detection...")
        df = rules_df.copy()
        
        # Sort by rule and time to compute deltas
        df = df.sort_values(['rule_id', 'window_start'])
        
        # Compute features
        df['rolling_mean'] = df.groupby('rule_id')['confidence'].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df['rolling_std'] = df.groupby('rule_id')['confidence'].transform(lambda x: x.rolling(3, min_periods=1).std()).fillna(0)
        
        # z-score (avoid div by zero)
        df['z_score_confidence'] = np.where(df['rolling_std'] > 0, 
                                            (df['confidence'] - df['rolling_mean']) / df['rolling_std'], 
                                            0)
                                            
        df['lift_delta'] = df.groupby('rule_id')['lift'].diff().fillna(0)
        df['utility_delta'] = df.groupby('rule_id')['utility_support'].diff().fillna(0)
        
        feature_cols = ['z_score_confidence', 'lift_delta', 'utility_delta']
        X = df[feature_cols]
        
        # Fit and predict
        self.iso_forest.fit(X)
        
        # anomaly_score: negative is anomaly, lower is more anomalous
        scores = self.iso_forest.score_samples(X)
        is_anomaly = self.iso_forest.predict(X) == -1
        
        df['anomaly_score'] = scores
        df['is_anomaly'] = is_anomaly
        
        return df[['rule_id', 'window_start', 'anomaly_score', 'is_anomaly']]
