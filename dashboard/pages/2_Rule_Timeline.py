import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme

st.set_page_config(page_title="Rule Timeline | RulePulse", layout="wide")
apply_custom_theme()

st.title("Rule Timeline & Forecasting")
st.markdown("Analyze historical confidence and future predictions for individual rules.")

raw_rules = load_table("raw_rules")
forecasts = load_table("rule_forecasts")

if raw_rules.empty or forecasts.empty:
    st.warning("Data not available. Please run the offline pipeline.")
else:
    # Rule selector
    unique_rules = raw_rules['rule_id'].unique()
    selected_rule = st.selectbox("Select a Rule to Analyze:", unique_rules)
    
    rule_history = raw_rules[raw_rules['rule_id'] == selected_rule].sort_values('window_start')
    rule_forecast = forecasts[forecasts['rule_id'] == selected_rule]
    
    if not rule_history.empty and not rule_forecast.empty:
        fig = go.Figure()
        
        # Historical line
        fig.add_trace(go.Scatter(
            x=rule_history['window_end'], 
            y=rule_history['confidence'],
            mode='lines+markers',
            name='Historical Confidence',
            line=dict(color='#2196F3', width=3)
        ))
        
        # Forecast point
        last_hist = rule_history.iloc[-1]
        forecast_row = rule_forecast.iloc[-1]
        
        # Create a line connecting last historical to forecast
        fc_x = [last_hist['window_end'], pd.to_datetime(last_hist['window_end']) + pd.Timedelta(days=7)]
        fc_y = [last_hist['confidence'], forecast_row['predicted_confidence']]
        
        fig.add_trace(go.Scatter(
            x=fc_x, 
            y=fc_y,
            mode='lines+markers',
            name='Forecasted Confidence',
            line=dict(color='#FF9800', width=3, dash='dash')
        ))
        
        # Confidence Interval Shading
        fig.add_trace(go.Scatter(
            x=[fc_x[1], fc_x[1]],
            y=[forecast_row['conf_interval_lower'], forecast_row['conf_interval_upper']],
            mode='lines',
            name='95% CI',
            line=dict(color='rgba(255, 152, 0, 0.4)', width=10)
        ))
        
        fig.update_layout(
            title=f"Timeline for: {selected_rule}",
            xaxis_title="Window End Date",
            yaxis_title="Confidence",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#FAFAFA',
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"**Will this rule be relevant in 30 days?** {'Yes ✅' if forecast_row['is_relevant_30_days'] else 'No ❌'}")
