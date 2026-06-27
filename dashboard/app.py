import streamlit as st
from components import apply_custom_theme

st.set_page_config(
    page_title="RulePulse | Retail Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_theme()

st.sidebar.title("⚡ RulePulse")
st.sidebar.markdown("Temporal Association Rule Mining & Intelligence Platform")

st.title("Welcome to RulePulse")
st.markdown("""
### Enterprise-Grade Market Basket Intelligence

RulePulse goes beyond static association rules. It uses a 5-layer Machine Learning stack to:
- **Forecast** future rule confidence.
- **Classify** rule lifecycles (Emerging, Stable, Declining).
- **Cluster** rules by temporal behavior.
- **Rank** rules by actionable business impact.
- **Detect** sudden drift and anomalies.

Please navigate using the sidebar to explore the insights.

*Ensure you have executed `python pipeline.py` to populate the offline database before viewing reports.*
""")
