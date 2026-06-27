import pandas as pd
from river.drift import ADWIN

class DriftDetector:
    def __init__(self, config):
        self.delta = config["ml"]["drift"]["adwin_delta"]

    def detect(self, rules_df):
        print("Running ADWIN Drift Detection...")
        df = rules_df.copy()
        df = df.sort_values(['rule_id', 'window_start'])
        
        events = []
        
        for rule, group in df.groupby('rule_id'):
            detector = ADWIN(delta=self.delta)
            
            history = []
            for _, row in group.iterrows():
                val = row['confidence']
                detector.update(val)
                history.append(val)
                
                if detector.drift_detected:
                    idx = len(history)
                    pre_mean = sum(history[:-1]) / max(1, len(history)-1)
                    post_mean = history[-1]
                    magnitude = post_mean - pre_mean
                    
                    events.append({
                        'rule_id': rule,
                        'drift_window_start': row['window_start'],
                        'pre_mean': pre_mean,
                        'post_mean': post_mean,
                        'magnitude': magnitude
                    })
                    
        cols = ['rule_id', 'drift_window_start', 'pre_mean', 'post_mean', 'magnitude']
        if not events:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(events)
