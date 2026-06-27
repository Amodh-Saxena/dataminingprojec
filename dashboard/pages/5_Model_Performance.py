import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme

st.set_page_config(page_title="Model Performance | RulePulse", layout="wide")
apply_custom_theme()

st.title("Model Performance Metrics")
st.markdown("Evaluation metrics for the offline 5-layer Machine Learning stack.")

metrics = load_table("model_metrics")

if metrics.empty:
    st.warning("Performance metrics not found.")
else:
    m = metrics.iloc[0]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Forecaster MAE</div>
            <div class="metric-value">{m.get('Forecaster_MAE', 'N/A')}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Lifecycle Accuracy</div>
            <div class="metric-value">{m.get('Lifecycle_Accuracy', 'N/A')}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Ranker NDCG@10</div>
            <div class="metric-value">{m.get('Ranker_NDCG_10', 'N/A')}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">IF Contamination</div>
            <div class="metric-value">{m.get('Anomaly_Contamination', 'N/A')}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.divider()
    
    st.markdown("""
    ### Why These Metrics Matter
    - **Forecaster MAE (Mean Absolute Error)**: Indicates how close our LightGBM predictions are to actual future confidence. Lower is better.
    - **Lifecycle Accuracy**: The Random Forest's ability to classify rules matching the STL decomposition's self-supervised labels.
    - **Ranker NDCG@10 (Normalized Discounted Cumulative Gain)**: Measures the quality of our Action Ranker's top 10 recommendations. A value > 0.9 is excellent for LambdaRank.
    """)
