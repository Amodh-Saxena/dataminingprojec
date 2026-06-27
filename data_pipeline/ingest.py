import os
import yaml
import zipfile
import subprocess
from pathlib import Path

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def download_instacart_data(raw_dir):
    """
    Downloads the Instacart Market Basket Analysis dataset from Kaggle.
    Requires kaggle CLI configured with API token in ~/.kaggle/kaggle.json
    """
    dataset = "instacart-market-basket-analysis"
    
    # Check if files already exist
    expected_files = ['orders.csv', 'order_products__prior.csv', 'products.csv']
    if all((Path(raw_dir) / f).exists() for f in expected_files):
        print("Raw dataset files already exist. Skipping download.")
        return

    print(f"Downloading {dataset} from Kaggle...")
    try:
        subprocess.run([
            "kaggle", "competitions", "download", "-c", dataset, "-p", raw_dir
        ], check=True)
        
        zip_path = Path(raw_dir) / f"{dataset}.zip"
        if zip_path.exists():
            print("Extracting dataset...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(raw_dir)
            
            # Extract nested zips if present
            for item in Path(raw_dir).glob("*.zip"):
                if item.name != f"{dataset}.zip":
                    with zipfile.ZipFile(item, 'r') as z:
                        z.extractall(raw_dir)
                    os.remove(item)
            os.remove(zip_path)
            print("Extraction complete.")
    except Exception as e:
        print(f"Error downloading dataset. Ensure Kaggle API is configured. {e}")
        print("Please manually download the dataset to data/raw/")

if __name__ == "__main__":
    config = load_config()
    raw_dir = config["paths"]["data_raw"]
    os.makedirs(raw_dir, exist_ok=True)
    download_instacart_data(raw_dir)
