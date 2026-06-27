# RulePulse

RulePulse is an industry-grade **Temporal Association Rule Mining System** and retail intelligence platform built for data scientists and category managers.

It moves beyond static market basket analysis by tracking how association rules between products evolve over time. It leverages a 5-layer Machine Learning stack to forecast, cluster, classify, rank, and narrate the lifecycle of rules.

## The 5-Layer ML Stack
1. **Forecaster (LightGBM)**: Predicts future rule confidence.
2. **Lifecycle Classifier (Random Forest)**: Categorizes rules as Emerging, Stable, Declining, Seasonal, or Volatile.
3. **Temporal Clustering (UMAP + HDBSCAN)**: Groups rules by their behavioral shape over time.
4. **Action Ranker (LightGBM LambdaRank)**: Ranks rules by actionable impact.
5. **Anomaly Detector (Isolation Forest)**: Identifies anomalous spikes or drops in rule behavior.
- **Statistical Drift (ADWIN)**: Detects concept drift in real-time confidence streams.

## Dataset & Synthetic Dates Notice
This platform is built around the **Instacart Market Basket Dataset** (Kaggle). 

> [!NOTE]
> **Reconstructed / Synthetic Dates**
> The original Instacart dataset provides temporal sequences via a `days_since_prior_order` column rather than absolute timestamps. To simulate a real-world continuous data feed for temporal mining:
> - The first order of every user is anchored to a base date (e.g., `2023-01-01`).
> - Subsequent order dates are reconstructed by cumulatively summing the `days_since_prior_order` feature.
> - This provides realistic, mathematically sound longitudinal data for the time-series feature extraction (`tsfresh`) and ML layers.

## Architecture
The system strictly enforces an **Offline / Online** separation:
- `pipeline.py` executes all data mining (Temporal FP-Growth) and Machine Learning models offline, pushing results to SQLite.
- The `Streamlit` Dashboard acts as a read-only presentation layer, directly querying SQLite to ensure high performance and zero synchronous model latency at startup.

## Getting Started
1. `pip install -r requirements.txt`
2. Run `python pipeline.py` (offline processing).
3. Run `streamlit run dashboard/app.py`.
