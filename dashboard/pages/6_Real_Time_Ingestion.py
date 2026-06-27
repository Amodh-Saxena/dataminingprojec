import streamlit as st
import pandas as pd
import sys
import os
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme, get_db_connection
from data_pipeline.generator import generate_synthetic_transactions, generate_real_time_delta
import subprocess
from pathlib import Path

st.set_page_config(page_title="Real-Time Ingestion | RulePulse", layout="wide")
apply_custom_theme()

st.title("Real-Time Data Ingestion & Streaming")
st.markdown("Inject new transactions into the pipeline to simulate real-time ML updates.")

processed_dir = Path("data/processed")
baskets_path = processed_dir / "baskets.parquet"

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Initialize Baseline (If Empty)")
    st.markdown("If you don't have the Kaggle dataset, generate a realistic 90-day synthetic baseline to train the ML layers.")
    
    if st.button("Generate Synthetic Baseline"):
        with st.spinner("Generating 90 days of synthetic transactions..."):
            processed_dir.mkdir(exist_ok=True, parents=True)
            df = generate_synthetic_transactions(days_of_history=90)
            df.to_parquet(baskets_path, index=False)
            st.success(f"Generated {len(df)} transactions. Now run the main pipeline offline!")

with col2:
    st.subheader("2. Stream Live Transactions")
    st.markdown("Generates a new 7-day window of live transactions, appends it, and triggers an incremental pipeline run.")
    
    if st.button("Pump Real-Time Data (7 Days)"):
        if not baskets_path.exists():
            st.error("Baseline data not found. Please initialize first.")
        else:
            with st.spinner("Pumping live data and running incremental ML pipeline..."):
                old_df = pd.read_parquet(baskets_path)
                latest_date = pd.to_datetime(old_df['order_date']).max()
                
                new_df = generate_real_time_delta(latest_date, num_days=7)
                combined = pd.concat([old_df, new_df], ignore_index=True)
                combined.to_parquet(baskets_path, index=False)
                
                # Execute pipeline (in a real app, this would be an async task queue like Celery)
                subprocess.run(["python", "pipeline.py"])
                
                st.success(f"Appended {len(new_df)} live transactions. Dashboard metrics updated!")
                
st.divider()

raw_rules = load_table("raw_rules")
if not raw_rules.empty:
    st.metric("Latest Pipeline Run Window End", str(raw_rules['window_end'].max()))
