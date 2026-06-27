import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

class LifecycleClassifier:
    def __init__(self, config):
        self.rf = RandomForestClassifier(
            n_estimators=config["ml"]["classifier"]["n_estimators"],
            max_depth=config["ml"]["classifier"]["max_depth"],
            random_state=42
        )
        self.train_split_ratio = config["ml"]["classifier"]["train_split_ratio"]
        self.feature_cols = None
        
    def _generate_self_supervised_labels(self, rules_df):
        """
        Uses STL decomposition on each rule's confidence history to assign 
        a weak/self-supervised label for training.
        """
        labels = {}
        for rule, group in rules_df.groupby('rule_id'):
            y = group.sort_values('window_start')['confidence'].values
            
            if len(y) < 4:
                labels[rule] = 'VOLATILE'
                continue
                
            # For short histories, STL might fail. We can pad or use simple heuristics if too short.
            # STL requires at least 2 full periods. Assume period=4 for simplicity if len >= 8
            if len(y) >= 8:
                try:
                    res = STL(y, period=4, robust=True).fit()
                    trend_slope = res.trend[-1] - res.trend[0]
                    seasonal_amp = np.max(res.seasonal) - np.min(res.seasonal)
                    resid_var = np.var(res.resid)
                    
                    if seasonal_amp > 0.15:
                        labels[rule] = 'SEASONAL'
                    elif resid_var > 0.05:
                        labels[rule] = 'VOLATILE'
                    elif trend_slope > 0.1:
                        labels[rule] = 'EMERGING'
                    elif trend_slope < -0.1:
                        labels[rule] = 'DECLINING'
                    else:
                        labels[rule] = 'STABLE'
                    continue
                except:
                    pass
            
            # Fallback heuristics
            trend_slope = y[-1] - y[0]
            variance = np.var(y)
            
            if variance > 0.05:
                labels[rule] = 'VOLATILE'
            elif trend_slope > 0.1:
                labels[rule] = 'EMERGING'
            elif trend_slope < -0.1:
                labels[rule] = 'DECLINING'
            else:
                labels[rule] = 'STABLE'
                
        return pd.Series(labels, name='label')

    def train_and_predict(self, rules_df, features_df):
        print("Training Lifecycle Classifier (Random Forest)...")
        # 1. Generate weak labels
        labels = self._generate_self_supervised_labels(rules_df)
        
        # 2. Prepare dataset
        df = features_df.merge(labels, left_on='rule_id', right_index=True)
        self.feature_cols = [c for c in features_df.columns if c != 'rule_id']
        
        X = df[self.feature_cols].fillna(0)
        y = df['label']
        
        # Train / Test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=self.train_split_ratio, random_state=42)
        
        # Train model
        self.rf.fit(X_train, y_train)
        
        # Evaluate
        preds = self.rf.predict(X_test)
        print("Lifecycle Classifier Evaluation:")
        print(classification_report(y_test, preds, zero_division=0))
        
        # 3. Predict on all to get probability distribution
        all_preds = self.rf.predict(X)
        all_probs = self.rf.predict_proba(X)
        
        results = df[['rule_id']].copy()
        results['lifecycle_label'] = all_preds
        
        # Store probabilities for each class
        for i, class_name in enumerate(self.rf.classes_):
            results[f'prob_{class_name}'] = all_probs[:, i]
            
        return results
