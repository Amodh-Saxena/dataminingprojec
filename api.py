from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import pandas as pd
import yaml
from pydantic import BaseModel

app = FastAPI(title="RulePulse SaaS API", description="API serving Temporal ML Rule Insights")

# Enable CORS for Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return sqlite3.connect(config["paths"]["db_path"], check_same_thread=False)

@app.get("/api/overview")
def get_overview():
    conn = get_db()
    try:
        total_rules = pd.read_sql("SELECT COUNT(*) as count FROM raw_rules", conn).iloc[0]["count"]
        active_clusters = pd.read_sql("SELECT COUNT(DISTINCT cluster_id) as count FROM rule_clusters", conn).iloc[0]["count"]
        
        # Get lifecycle distribution
        lifecycle_df = pd.read_sql("SELECT lifecycle_label, COUNT(*) as count FROM rule_lifecycle GROUP BY lifecycle_label", conn)
        lifecycle_stats = lifecycle_df.set_index('lifecycle_label')['count'].to_dict()
        
        # Get latest anomalies count
        anomalies_count = pd.read_sql("SELECT COUNT(*) as count FROM rule_anomalies WHERE is_anomaly=1", conn).iloc[0]["count"]
        
        return {
            "total_rules": int(total_rules),
            "active_behavior_groups": int(active_clusters),
            "lifecycle_stats": lifecycle_stats,
            "surprise_trends_count": int(anomalies_count)
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        conn.close()

@app.get("/api/ranked_rules")
def get_ranked_rules(limit: int = 10):
    conn = get_db()
    try:
        safe_limit = max(1, min(limit, 100))

        # Join ranked rules against one representative raw rule row per rule_id.
        # raw_rules stores each rule over many time windows, while ranked_rules is
        # already one row per rule.
        query = f"""
            WITH latest_rules AS (
                SELECT rr.*
                FROM raw_rules rr
                INNER JOIN (
                    SELECT rule_id, MAX(window_start) AS latest_window
                    FROM raw_rules
                    GROUP BY rule_id
                ) latest
                    ON rr.rule_id = latest.rule_id
                    AND rr.window_start = latest.latest_window
            )
            SELECT 
                r.rule_id,
                rw.antecedent AS antecedents,
                rw.consequent AS consequents,
                r.ranked_score AS action_score,
                l.lifecycle_label,
                c.cluster_id
            FROM ranked_rules r
            LEFT JOIN latest_rules rw ON r.rule_id = rw.rule_id
            LEFT JOIN rule_lifecycle l ON r.rule_id = l.rule_id
            LEFT JOIN rule_clusters c ON r.rule_id = c.rule_id
            ORDER BY r.ranked_score DESC
            LIMIT {safe_limit}
        """
        df = pd.read_sql(query, conn)
        return df.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}
    finally:
        conn.close()
