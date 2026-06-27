import streamlit as st
import pandas as pd
import sys
import os

# Ensure we can import components
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme, plot_lifecycle_distribution

st.set_page_config(page_title="Overview | RulePulse", layout="wide")
apply_custom_theme()

st.title("Top Actionable Rules")
st.markdown("Ranked by ML Layer 4 (LambdaRank) considering Lift, Utility, Lifecycle, and Predictability.")

ranked_rules = load_table("ranked_rules")
raw_rules = load_table("raw_rules")
lifecycle = load_table("rule_lifecycle")
narratives = load_table("rule_narratives")

if ranked_rules.empty:
    st.warning("No data found. Please run `python pipeline.py` offline first.")
else:
    # Get latest windows for display
    latest_window = raw_rules['window_start'].max()
    latest_raw = raw_rules[raw_rules['window_start'] == latest_window]
    
    df = ranked_rules.merge(latest_raw, on='rule_id', how='left')
    df = df.merge(lifecycle[['rule_id', 'lifecycle_label']], on='rule_id', how='left')
    df = df.merge(narratives[['rule_id', 'narrative']], on='rule_id', how='left')
    
    df = df.sort_values('ranked_score', ascending=False)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Top 10 Rules to Act On")
        display_df = df[['antecedent', 'consequent', 'confidence', 'lift', 'utility_support', 'lifecycle_label', 'ranked_score']].head(10)
        
        # Format columns
        display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
        display_df['lift'] = display_df['lift'].apply(lambda x: f"{x:.2f}x")
        display_df['utility_support'] = display_df['utility_support'].apply(lambda x: f"{x:.4f}")
        display_df['ranked_score'] = display_df['ranked_score'].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(display_df, use_container_width=True)
        
        st.subheader("LLM Insights (Claude API / Local Ollama)")
        top_rule = df.iloc[0]
        st.info(f"**Top Rule Narrative ({top_rule['antecedent']} -> {top_rule['consequent']})**\n\n{top_rule['narrative']}")
        
    with col2:
        st.subheader("Lifecycle Distribution")
        fig = plot_lifecycle_distribution(lifecycle)
        st.plotly_chart(fig, use_container_width=True)
