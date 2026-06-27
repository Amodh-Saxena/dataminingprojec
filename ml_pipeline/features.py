import pandas as pd
from tsfresh import extract_features
from tsfresh.feature_extraction import MinimalFCParameters

def extract_rule_features(rules_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts time series features for each rule using tsfresh.
    rules_df must contain: [rule_id, window_start, confidence]
    """
    print("Extracting time-series features with tsfresh...")
    
    # tsfresh requires a long format with ID, Time, and Value columns
    ts_data = rules_df[['rule_id', 'window_start', 'confidence']].copy()
    ts_data = ts_data.sort_values(by=['rule_id', 'window_start'])
    
    # Minimal parameters to avoid blowing up memory with thousands of features
    # Minimal includes: sum, length, median, mean, standard deviation, variance, root mean square, max, min
    settings = MinimalFCParameters()
    
    # We also add linear trend slope manually if needed or via comprehensive settings
    features = extract_features(
        ts_data, 
        column_id='rule_id', 
        column_sort='window_start', 
        column_value='confidence',
        default_fc_parameters=settings,
        impute_function=None,
        disable_progressbar=True,
        n_jobs=0
    )
    
    # Add manual features requested in the prompt
    # Linear trend slope
    def get_slope(group):
        if len(group) < 2:
            return 0.0
        y = group['confidence'].values
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        return slope
        
    import numpy as np
    slopes = ts_data.groupby('rule_id').apply(get_slope).rename('trend_slope')
    features = features.join(slopes)
    
    features = features.reset_index().rename(columns={'index': 'rule_id'})
    return features
