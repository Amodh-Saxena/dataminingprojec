import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import yaml

@st.cache_resource
def get_db_connection():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    conn = sqlite3.connect(config["paths"]["db_path"], check_same_thread=False)
    return conn

def load_table(table_name):
    conn = get_db_connection()
    try:
        return pd.read_sql(f"SELECT * FROM {table_name}", conn)
    except:
        return pd.DataFrame()

def apply_custom_theme():
    """
    Applies custom CSS for a premium SaaS look.
    """
    st.markdown("""
        <style>
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        .metric-card {
            background-color: #1E2127;
            padding: 1.5rem;
            border-radius: 10px;
            border: 1px solid #2D3139;
        }
        .metric-title {
            color: #A0A5B1;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .metric-value {
            color: #4CAF50;
            font-size: 1.8rem;
            font-weight: bold;
            margin-top: 0.5rem;
        }
        </style>
    """, unsafe_allow_html=True)

def plot_lifecycle_distribution(lifecycle_df):
    if lifecycle_df.empty:
        return go.Figure()
        
    counts = lifecycle_df['lifecycle_label'].value_counts().reset_index()
    counts.columns = ['Lifecycle', 'Count']
    
    color_map = {
        'EMERGING': '#4CAF50',
        'STABLE': '#2196F3',
        'DECLINING': '#F44336',
        'SEASONAL': '#FF9800',
        'VOLATILE': '#9C27B0'
    }
    
    fig = px.pie(counts, values='Count', names='Lifecycle', hole=0.7, 
                 color='Lifecycle', color_discrete_map=color_map)
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#FAFAFA',
        margin=dict(t=20, b=20, l=20, r=20),
        showlegend=False
    )
    fig.update_traces(textposition='outside', textinfo='percent+label')
    return fig
