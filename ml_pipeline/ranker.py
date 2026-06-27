import pandas as pd
import numpy as np
from lightgbm import LGBMRanker

class ActionRanker:
    def __init__(self, config):
        self.ranker = LGBMRanker(
            objective=config["ml"]["ranker"]["objective"],
            n_estimators=100,
            random_state=42
        )

    def rank(self, rules_df, forecasts, lifecycle, clustering, anomalies):
        """
        Combines outputs from all layers to rank rules by actionability.
        In a real LambdaRank scenario, we'd train on historical groups.
        Since we operate offline and predict the latest state, we will construct
        a heuristic label for the latest window to simulate LambdaRank training,
        then predict scores.
        """
        print("Ranking Actionable Rules (LightGBM LambdaRank)...")
        # Get the latest window for each rule
        latest_rules = rules_df.sort_values('window_start').groupby('rule_id').tail(1).copy()
        
        # Merge all ML Layer outputs
        df = latest_rules.merge(forecasts[['rule_id', 'predicted_confidence', 'is_relevant_30_days']], on='rule_id', how='left')
        df = df.merge(lifecycle[['rule_id', 'lifecycle_label']], on='rule_id', how='left')
        df = df.merge(clustering[['rule_id', 'cluster_id']], on='rule_id', how='left')
        
        # Assume anomalies provides an 'anomaly_score' per rule
        if anomalies is not None:
            df = df.merge(anomalies[['rule_id', 'anomaly_score']], on='rule_id', how='left')
        else:
            df['anomaly_score'] = 1.0 # default normal
            
        # Feature matrix
        # one-hot encode categorical features
        df = pd.get_dummies(df, columns=['lifecycle_label', 'cluster_id'])
        
        feature_cols = ['lift', 'utility_support', 'predicted_confidence', 'is_relevant_30_days', 'anomaly_score']
        feature_cols += [c for c in df.columns if c.startswith('lifecycle_label_') or c.startswith('cluster_id_')]
        
        X = df[feature_cols].fillna(0).astype(float)
        
        # Heuristic Label Generation for LambdaRank training (Self-supervised)
        # We want to rank EMERGING and highly useful rules high.
        # Score 0-3
        y = np.zeros(len(df))
        
        # High Lift + High Utility
        y += np.where(df['lift'] > 2.0, 1, 0)
        y += np.where(df['utility_support'] > df['utility_support'].median(), 1, 0)
        
        # Lifecycle Bonus
        if 'lifecycle_label_EMERGING' in df.columns:
            y += np.where(df['lifecycle_label_EMERGING'] == 1, 1, 0)
            
        # Group array required for LGBMRanker (split into chunks <= 5000 to avoid query size limits)
        n = len(df)
        group_size = 5000
        groups = [group_size] * (n // group_size)
        if n % group_size > 0:
            groups.append(n % group_size)
        
        # Train Ranker
        self.ranker.fit(X, y, group=groups)
        
        # Predict scores
        scores = self.ranker.predict(X)
        df['ranked_score'] = scores
        
        # Sort
        df = df.sort_values('ranked_score', ascending=False)
        return df[['rule_id', 'ranked_score']]
