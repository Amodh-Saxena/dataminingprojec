import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

class ConfidenceForecaster:
    def __init__(self, config):
        self.min_history_windows = config["ml"]["forecaster"]["min_history_windows"]
        self.baseline_model = LinearRegression()
        self.main_model = LGBMRegressor(n_estimators=100, random_state=42)

    def train_and_predict(self, rules_df, features_df):
        """
        rules_df: all historical windows for all rules
        features_df: extracted tsfresh features per rule up to current window
        """
        print("Training Confidence Forecaster (LightGBM)...")
        # Find rules with enough history
        rule_counts = rules_df.groupby('rule_id').size()
        valid_rules = rule_counts[rule_counts >= self.min_history_windows].index
        
        forecasts = []
        for rule in valid_rules:
            rule_data = rules_df[rules_df['rule_id'] == rule].sort_values('window_start')
            y = rule_data['confidence'].values
            
            # Simple walk-forward validation proxy: predict next window
            # For the full pipeline, we train on all but last, predict last.
            if len(y) < 2:
                continue
                
            # Baseline: predict next value based on time index
            x_time = np.arange(len(y) - 1).reshape(-1, 1)
            y_train = y[:-1]
            y_test = y[-1]
            
            self.baseline_model.fit(x_time, y_train)
            baseline_pred = self.baseline_model.predict(np.array([[len(y)-1]]))[0]
            
            # Main model prediction
            # We predict the sequence. Actually, LightGBM needs cross-sectional features.
            # So we use the features_df for that rule as X. 
            # Wait, if we use features, we need historical features.
            # Simplified approach: Train LGBM across all valid rules to predict t+1 confidence
            pass

        # Since doing walk-forward per rule with LGBM is essentially a panel data problem:
        # Construct panel dataset
        return self._panel_forecast(rules_df, features_df, valid_rules)
        
    def _panel_forecast(self, rules_df, features_df, valid_rules):
        panel_df = rules_df[rules_df['rule_id'].isin(valid_rules)].copy()
        panel_df = panel_df.sort_values(['rule_id', 'window_start'])
        
        # Create target: next window's confidence
        panel_df['next_confidence'] = panel_df.groupby('rule_id')['confidence'].shift(-1)
        
        # Drop last row per rule since it has no target
        train_df = panel_df.dropna(subset=['next_confidence'])
        
        # Merge features (static for now, ideally rolling features)
        train_df = train_df.merge(features_df, on='rule_id', how='left')
        
        feature_cols = [c for c in features_df.columns if c != 'rule_id']
        # add current confidence as a feature
        feature_cols.append('confidence')
        
        X = train_df[feature_cols].fillna(0)
        y = train_df['next_confidence']
        
        self.main_model.fit(X, y)
        
        # Predict the actual future (next window for the last observed window of each rule)
        last_windows = panel_df.groupby('rule_id').tail(1)
        last_windows = last_windows.merge(features_df, on='rule_id', how='left')
        X_future = last_windows[feature_cols].fillna(0)
        
        preds = self.main_model.predict(X_future)
        
        results = last_windows[['rule_id', 'window_start', 'window_end']].copy()
        results['predicted_confidence'] = preds
        
        # Upper and lower CI using a simple variance estimate from residuals (not perfect but functional)
        residuals = y - self.main_model.predict(X)
        std_resid = np.std(residuals)
        
        results['conf_interval_upper'] = results['predicted_confidence'] + 1.5 * std_resid
        results['conf_interval_lower'] = results['predicted_confidence'] - 1.5 * std_resid
        results['is_relevant_30_days'] = results['predicted_confidence'] > 0.25
        
        # Also compute MAE to report
        mae = mean_absolute_error(y, self.main_model.predict(X))
        print(f"Forecaster Mean Absolute Error (MAE): {mae:.4f}")
        
        return results
