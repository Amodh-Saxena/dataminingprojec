import hashlib

def get_product_utility(product_name: str) -> float:
    """
    Computes a deterministic utility (price tier) for a product based on its name.
    
    In a real production environment, this would hit a pricing database.
    Here we use a combination of keyword heuristics and deterministic hashing
    to simulate a realistic distribution of product prices.
    
    Price Tiers:
    - Keywords like 'organic', 'premium' -> higher base utility
    - Keywords like 'store brand', 'value' -> lower base utility
    - Hashed randomness adds noise.
    """
    name_lower = str(product_name).lower()
    
    base_utility = 5.0
    
    if "organic" in name_lower or "premium" in name_lower or "artisan" in name_lower:
        base_utility += 4.0
    if "value" in name_lower or "budget" in name_lower or "store brand" in name_lower:
        base_utility -= 2.0
        
    # Add deterministic noise between 0.0 and 10.0 using MD5 hash
    hash_obj = hashlib.md5(name_lower.encode())
    hash_int = int(hash_obj.hexdigest(), 16)
    noise = (hash_int % 100) / 10.0  # 0.0 to 9.9
    
    utility = base_utility + noise
    return max(0.5, round(utility, 2))

def compute_transaction_utility(product_names: list) -> float:
    """
    Computes the total utility of a single transaction (basket).
    """
    return sum(get_product_utility(name) for name in product_names)
