import streamlit as st
import plotly.express as px
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dashboard.components import load_table, apply_custom_theme

st.set_page_config(page_title="Temporal Clustering | RulePulse", layout="wide")
apply_custom_theme()

st.title("Temporal Behavior Clustering")
st.markdown("Rules are grouped based on the shape of their confidence trajectory over time using UMAP and HDBSCAN.")

clusters = load_table("rule_clusters")

if clusters.empty:
    st.warning("Cluster data not available.")
else:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        fig = px.scatter(
            clusters, 
            x='umap_x', 
            y='umap_y', 
            color='cluster_name',
            hover_data=['rule_id'],
            title="UMAP Projection of Rule Trajectories",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#FAFAFA'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Cluster Distribution")
        counts = clusters['cluster_name'].value_counts().reset_index()
        counts.columns = ['Cluster', 'Count']
        st.dataframe(counts, use_container_width=True)
