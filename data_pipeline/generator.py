import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_transactions(num_users=20, days_of_history=90, base_date="2023-01-01"):
    """
    Generates a realistic (non-toy) transaction history to act as a baseline 
    if Kaggle data is unavailable, or to generate real-time delta chunks.
    """
    print(f"Generating synthetic baseline history ({days_of_history} days)...")
    np.random.seed(42)
    start_date = pd.to_datetime(base_date)
    
    # Core products with underlying association rules
    products = ['Organic Bananas', 'Organic Avocados', 'Whole Milk', 'Strawberries', 
                'Baby Spinach', 'Large Lemon', 'Limes', 'Organic Raspberries', 
                'Organic Blueberries', 'Organic Garlic', 'Organic Zucchini', 'Bacon']
                
    transactions = []
    order_id = 1
    
    # We embed some true rules: (Bananas -> Avocados), (Milk -> Strawberries)
    # We embed a seasonal rule (Bacon spikes on weekends)
    # We embed an emerging rule (Zucchini -> Garlic gradually increasing)
    
    for day in range(days_of_history):
        current_date = start_date + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5
        
        # Emerging probability increases over time
        emerging_prob = 0.05 + (0.35 * (day / max(1, days_of_history)))
        
        daily_orders = np.random.randint(10, 30)
        for _ in range(daily_orders):
            user = np.random.randint(1, num_users + 1)
            basket_size = np.random.randint(2, 8)
            basket = list(np.random.choice(products, size=basket_size, replace=False))
            
            # Embed Bananas -> Avocados (stable strong rule)
            if 'Organic Bananas' in basket and np.random.random() < 0.6:
                if 'Organic Avocados' not in basket:
                    basket.append('Organic Avocados')
                    
            # Embed Milk -> Strawberries (stable medium rule)
            if 'Whole Milk' in basket and np.random.random() < 0.4:
                if 'Strawberries' not in basket:
                    basket.append('Strawberries')
                    
            # Embed Seasonal: Bacon on weekends
            if is_weekend and np.random.random() < 0.5:
                if 'Bacon' not in basket:
                    basket.append('Bacon')
                    
            # Embed Emerging: Zucchini -> Garlic
            if 'Organic Zucchini' in basket and np.random.random() < emerging_prob:
                if 'Organic Garlic' not in basket:
                    basket.append('Organic Garlic')
                    
            for item in set(basket):
                transactions.append({
                    'order_id': order_id,
                    'user_id': user,
                    'product_name': item,
                    'order_date': current_date
                })
            order_id += 1
            
    df = pd.DataFrame(transactions)
    df['order_date'] = pd.to_datetime(df['order_date'])
    return df

def generate_real_time_delta(latest_date, num_days=7):
    """
    Generates a new chunk of data continuing from the latest date.
    """
    return generate_synthetic_transactions(num_users=50, days_of_history=num_days, base_date=(latest_date + timedelta(days=1)).strftime("%Y-%m-%d"))
