import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
from mining.utility import compute_transaction_utility

class TemporalFPGrowth:
    def __init__(self, config):
        self.window_size_days = config["mining"]["window_size_days"]
        self.stride_days = config["mining"]["stride_days"]
        self.min_support = config["mining"]["min_support"]
        self.min_confidence = config["mining"]["min_confidence"]
        self.decay_rate = config["mining"]["decay_rate"]

    def process(self, df):
        """
        Input DataFrame must have: [order_id, user_id, product_name, order_date]
        """
        # Ensure dates are datetime
        df['order_date'] = pd.to_datetime(df['order_date'])
        
        min_date = df['order_date'].min()
        max_date = df['order_date'].max()
        
        results = []
        
        current_start = min_date
        while current_start + pd.Timedelta(days=self.window_size_days) <= max_date:
            current_end = current_start + pd.Timedelta(days=self.window_size_days)
            print(f"Mining window: {current_start.date()} to {current_end.date()}")
            
            # Slice window
            window_df = df[(df['order_date'] >= current_start) & (df['order_date'] < current_end)]
            
            if window_df.empty:
                current_start += pd.Timedelta(days=self.stride_days)
                continue
                
            window_rules = self._mine_window(window_df, current_start, current_end)
            if not window_rules.empty:
                results.append(window_rules)
                
            current_start += pd.Timedelta(days=self.stride_days)
            
        if results:
            final_df = pd.concat(results, ignore_index=True)
            return final_df
        return pd.DataFrame()

    def _mine_window(self, df, window_start, window_end):
        # Group to baskets
        baskets = df.groupby(['order_id', 'order_date'])['product_name'].apply(list).reset_index()
        
        if len(baskets) == 0:
            return pd.DataFrame()
            
        # Standard mlxtend prep
        te = TransactionEncoder()
        te_ary = te.fit_transform(baskets['product_name'])
        sparse_df = pd.DataFrame(te_ary, columns=te.columns_)
        
        # 1. Standard FP-Growth
        frequent_itemsets = fpgrowth(sparse_df, min_support=self.min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return pd.DataFrame()
            
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=self.min_confidence)
        if rules.empty:
            return pd.DataFrame()
            
        # 2. Compute Utility & Exponential Decay
        # T_now is window_end
        baskets['days_old'] = (window_end - baskets['order_date']).dt.days
        baskets['decay_weight'] = np.exp(-self.decay_rate * baskets['days_old'])
        baskets['tx_utility'] = baskets['product_name'].apply(compute_transaction_utility)
        
        total_utility_in_window = (baskets['tx_utility'] * baskets['decay_weight']).sum()
        total_decay_weight = baskets['decay_weight'].sum()
        
        # We need to compute weighted metrics for each rule
        # A rule is A -> B. We need support of AUB (rule support).
        
        def compute_custom_metrics(row):
            antecedents = set(row['antecedents'])
            consequents = set(row['consequents'])
            itemset = antecedents.union(consequents)
            
            # Find transactions containing the itemset
            # Optimization: since itemset sizes are small, subsetting lists is fast enough for demonstration
            # In a massive dataset, we'd use sparse matrices.
            contains_itemset = baskets['product_name'].apply(lambda tx: itemset.issubset(set(tx)))
            relevant_txs = baskets[contains_itemset]
            
            if relevant_txs.empty:
                return pd.Series({'weighted_support': 0.0, 'utility_support': 0.0})
                
            # weighted_support = sum(decay weights of txs containing itemset) / total_txs
            # Actually standard support is count / N. Weighted is sum(weight) / sum(all_weights)
            w_supp = relevant_txs['decay_weight'].sum() / total_decay_weight
            
            # utility_support = sum(tx_utility * decay_weight) / total_utility
            u_supp = (relevant_txs['tx_utility'] * relevant_txs['decay_weight']).sum() / total_utility_in_window
            
            return pd.Series({'weighted_support': w_supp, 'utility_support': u_supp})

        metrics_df = rules.apply(compute_custom_metrics, axis=1)
        rules = pd.concat([rules, metrics_df], axis=1)
        
        # Clean up columns and add window info
        rules['window_start'] = window_start
        rules['window_end'] = window_end
        
        # Format antecedents and consequents to strings
        rules['antecedent'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequent'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        
        # Create a unique rule ID
        rules['rule_id'] = rules['antecedent'] + " -> " + rules['consequent']
        
        return rules[['rule_id', 'antecedent', 'consequent', 'window_start', 'window_end', 
                      'support', 'confidence', 'lift', 'weighted_support', 'utility_support']]
