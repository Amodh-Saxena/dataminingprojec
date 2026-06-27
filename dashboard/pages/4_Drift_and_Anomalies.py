import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme

st.set_page_config(page_title="Drift & Anomalies | RulePulse", layout="wide")
apply_custom_theme()

st.title("Statistical Drift & Anomaly Alerts")
st.markdown("Identifies sudden, statistically significant changes in rule behavior.")

drift = load_table("rule_drift_events")
anomalies = load_table("rule_anomalies")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ADWIN Concept Drift Events")
    if drift.empty:
        st.info("No drift events detected yet.")
    else:
        st.markdown("Rules whose confidence stream triggered ADWIN change detection.")
        # Sort by magnitude absolute
        drift['abs_mag'] = drift['magnitude'].abs()
        drift = drift.sort_values('abs_mag', ascending=False).drop(columns=['abs_mag'])
        
        # Format
        drift['pre_mean'] = drift['pre_mean'].apply(lambda x: f"{x:.2%}")
        drift['post_mean'] = drift['post_mean'].apply(lambda x: f"{x:.2%}")
        drift['magnitude'] = drift['magnitude'].apply(lambda x: f"{x:+.2%}")
        
        st.dataframe(drift, use_container_width=True)

with col2:
    st.subheader("Isolation Forest Anomalies")
    if anomalies.empty:
        st.info("No anomalies detected.")
    else:
        st.markdown("Top 5% most anomalous window transitions based on multivariable z-scores.")
        true_anomalies = anomalies[anomalies['is_anomaly'] == 1].copy()
        true_anomalies = true_anomalies.sort_values('anomaly_score') # lower is more anomalous
        
        true_anomalies['anomaly_score'] = true_anomalies['anomaly_score'].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(true_anomalies[['rule_id', 'window_start', 'anomaly_score']], use_container_width=True)
