import os
import yaml
import pandas as pd
import numpy as np
from pathlib import Path

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def process_data(config):
    raw_dir = Path(config["paths"]["data_raw"])
    processed_dir = Path(config["paths"]["data_processed"])
    os.makedirs(processed_dir, exist_ok=True)

    print("Loading raw data...")
    orders = pd.read_csv(raw_dir / "orders.csv")
    order_products = pd.read_csv(raw_dir / "order_products__prior.csv")
    products = pd.read_csv(raw_dir / "products.csv")

    # Filter to only include prior orders (the main training set)
    orders = orders[orders['eval_set'] == 'prior']

    print("Filtering users...")
    # Filter: users with > min_orders_per_user
    min_orders = config["pipeline"]["min_orders_per_user"]
    user_counts = orders.groupby("user_id").size()
    valid_users = user_counts[user_counts > min_orders].index
    orders = orders[orders["user_id"].isin(valid_users)]

    print("Reconstructing dates...")
    # Reconstruct dates from days_since_prior_order
    # Replace NaN (first order) with 0
    orders['days_since_prior_order'] = orders['days_since_prior_order'].fillna(0)
    
    # Sort logically
    orders = orders.sort_values(['user_id', 'order_number'])
    
    # Cumulative sum per user
    orders['cumulative_days'] = orders.groupby('user_id')['days_since_prior_order'].cumsum()
    
    base_date = pd.to_datetime(config["pipeline"]["base_date"])
    orders['order_date'] = base_date + pd.to_timedelta(orders['cumulative_days'], unit='D')
    
    # Drop intermediate columns
    orders = orders.drop(columns=['eval_set', 'days_since_prior_order', 'cumulative_days'])

    print("Merging with products...")
    # Merge with order_products and products
    # We only need [order_id, user_id, product_name, order_date]
    df = order_products.merge(products[['product_id', 'product_name']], on='product_id')
    df = df.merge(orders[['order_id', 'user_id', 'order_date']], on='order_id')
    
    # Clean up and select columns
    baskets = df[['order_id', 'user_id', 'product_name', 'order_date']]
    
    # Save as parquet
    out_path = processed_dir / "baskets.parquet"
    print(f"Saving processed baskets to {out_path}...")
    baskets.to_parquet(out_path, index=False)
    print("Preprocessing complete.")

if __name__ == "__main__":
    config = load_config()
    process_data(config)
