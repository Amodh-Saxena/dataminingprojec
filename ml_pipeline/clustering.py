import pandas as pd
import numpy as np
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler

class TemporalClustering:
    def __init__(self, config):
        self.c = config["ml"]["clustering"]
        self.scaler = StandardScaler()
        self.reducer = umap.UMAP(
            n_components=self.c["umap_n_components"],
            n_neighbors=self.c["umap_n_neighbors"],
            min_dist=self.c["umap_min_dist"],
            metric='euclidean',
            random_state=42
        )
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.c["hdbscan_min_cluster_size"],
            min_samples=self.c["hdbscan_min_samples"],
            metric='euclidean'
        )

    def cluster(self, rules_df):
        """
        rules_df: [rule_id, window_start, confidence]
        Builds a feature matrix of (num_rules x num_windows), missing padded with -1.
        """
        print("Running UMAP + HDBSCAN Temporal Clustering...")
        # Pivot table: rows=rule_id, cols=window_start, values=confidence
        pivot_df = rules_df.pivot(index='rule_id', columns='window_start', values='confidence')
        
        # Pad shorter histories with -1
        pivot_df = pivot_df.fillna(-1.0)
        
        # Standardize per window column
        scaled_features = self.scaler.fit_transform(pivot_df)
        
        # UMAP
        embeddings = self.reducer.fit_transform(scaled_features)
        
        # HDBSCAN
        labels = self.clusterer.fit_predict(embeddings)
        
        # Reconstruct output
        results = pd.DataFrame({
            'rule_id': pivot_df.index,
            'umap_x': embeddings[:, 0],
            'umap_y': embeddings[:, 1],
            'cluster_id': labels
        })
        
        # Auto-name clusters based on trajectory shape (mean confidence ignoring -1)
        cluster_names = {}
        for c_id in np.unique(labels):
            if c_id == -1:
                cluster_names[c_id] = "Uncategorized (Noise)"
                continue
                
            c_rules = pivot_df.iloc[np.where(labels == c_id)[0]]
            c_rules = c_rules.replace(-1.0, np.nan)
            mean_traj = c_rules.mean()
            
            # Simple shape logic
            slope = mean_traj.iloc[-1] - mean_traj.iloc[0]
            if pd.isna(slope):
                cluster_names[c_id] = f"Cluster {c_id}"
                continue
                
            if slope > 0.1:
                name = "Evergreen Emerging"
            elif slope < -0.1:
                name = "Fading Association"
            else:
                if mean_traj.max() > mean_traj.mean() + 1.5 * mean_traj.std():
                    name = "Cyclical / Seasonal"
                else:
                    name = "Perennial Staple"
                    
            cluster_names[c_id] = f"{name} (C{c_id})"
            
        results['cluster_name'] = results['cluster_id'].map(cluster_names)
        return results
