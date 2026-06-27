import React, { useState, useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import { Activity, Zap, Target, Layers, ShoppingCart, ArrowRight, AlertCircle } from 'lucide-react';

const API_BASE_URL = 'http://127.0.0.1:8000';

const cleanRuleText = (value) => String(value || '').replace(/[[\]']/g, '');

function App() {
  const [overview, setOverview] = useState(null);
  const [rules, setRules] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const recommendationsRef = useRef(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [overviewRes, rulesRes] = await Promise.all([
          fetch(`${API_BASE_URL}/api/overview`),
          fetch(`${API_BASE_URL}/api/ranked_rules`)
        ]);

        if (!overviewRes.ok || !rulesRes.ok) {
          throw new Error('The RulePulse API is not responding correctly.');
        }
        
        const overviewData = await overviewRes.json();
        const rulesData = await rulesRes.json();

        if (overviewData.error) {
          throw new Error(overviewData.error);
        }
        
        setOverview(overviewData);
        if (rulesData.error) {
          throw new Error(rulesData.error);
        }
        setRules(Array.isArray(rulesData) ? rulesData : []);
      } catch (error) {
        console.error("Error fetching data:", error);
        setError(error.message || 'Unable to load RulePulse data.');
      } finally {
        setLoading(false);
      }
    };
    
    fetchData();
  }, []);

  const scrollToRecommendations = () => {
    recommendationsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  if (loading) {
    return (
      <div className="app-container" style={{ justifyContent: 'center', alignItems: 'center' }}>
        <motion.div 
          animate={{ rotate: 360 }} 
          transition={{ repeat: Infinity, duration: 1, ease: "linear" }}
        >
          <Zap size={48} color="var(--accent-primary)" />
        </motion.div>
        <h2 style={{ marginTop: '1rem', color: 'var(--text-secondary)' }}>Loading Insights...</h2>
      </div>
    );
  }

  return (
    <div className="app-container">
      <nav className="navbar">
        <div className="logo">
          <Zap size={24} />
          RulePulse
        </div>
        <button className="btn-primary" onClick={scrollToRecommendations}>
          Explore Data <ArrowRight size={16} />
        </button>
      </nav>

      <main className="main-content">
        <section className="header-section animate-fade-in">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <h1 className="header-title">Smart Retail Intelligence</h1>
            <p className="header-subtitle">
              Understand what your customers are buying together and how those trends are changing over time. 
              Powered by advanced Machine Learning, simplified for your business.
            </p>
          </motion.div>
        </section>

        <section className="dashboard-grid">
          <motion.div className="glass-card" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}>
            <div className="metric-label">
              <ShoppingCart size={16} /> Total Buying Patterns
            </div>
            <div className="metric-value">{overview?.total_rules?.toLocaleString() || 0}</div>
            <div className="metric-technical">Tech: Temporal FP-Growth Rules</div>
          </motion.div>

          <motion.div className="glass-card" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}>
            <div className="metric-label">
              <Layers size={16} /> Active Behavior Groups
            </div>
            <div className="metric-value">{overview?.active_behavior_groups || 0}</div>
            <div className="metric-technical">Tech: UMAP + HDBSCAN Clustering</div>
          </motion.div>

          <motion.div className="glass-card" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }}>
            <div className="metric-label">
              <Activity size={16} /> Surprise Trends
            </div>
            <div className="metric-value">{overview?.surprise_trends_count || 0}</div>
            <div className="metric-technical">Tech: Isolation Forest Anomalies</div>
          </motion.div>
        </section>

        <section ref={recommendationsRef} className="animate-fade-in" style={{ animationDelay: '0.4s' }}>
          <div className="glass-card">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.5rem' }}>
              <Target size={24} color="var(--accent-primary)" />
              <h2>Top Recommendations</h2>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
              The highest impact product combinations you should focus on right now.
              <br/><span className="metric-technical">Tech: LightGBM LambdaRank Action Scores</span>
            </p>
            
            {error ? (
              <div className="status-panel error-panel">
                <AlertCircle size={20} />
                <span>{error}</span>
              </div>
            ) : rules.length === 0 ? (
              <div className="status-panel">
                <span>No ranked recommendations are available yet. Run the offline pipeline to populate the latest scores.</span>
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table className="rules-table">
                  <thead>
                    <tr>
                      <th>If they buy...</th>
                      <th>They will also buy...</th>
                      <th>Trend Status</th>
                      <th>Behavior Group</th>
                      <th>Impact Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rules.map((rule, idx) => (
                      <motion.tr 
                        key={rule.rule_id}
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.5 + (idx * 0.05) }}
                      >
                        <td style={{ fontWeight: 500 }}>{cleanRuleText(rule.antecedents)}</td>
                        <td style={{ color: 'var(--accent-secondary)', fontWeight: 500 }}>
                          {cleanRuleText(rule.consequents)}
                        </td>
                        <td>
                          <span className={`badge ${rule.lifecycle_label?.toLowerCase() || ''}`}>
                            {rule.lifecycle_label || 'Unknown'}
                          </span>
                          <div className="metric-technical" style={{marginTop: '4px'}}>Lifecycle Classifier</div>
                        </td>
                        <td>
                          Group #{rule.cluster_id ?? 'N/A'}
                          <div className="metric-technical" style={{marginTop: '4px'}}>Temporal Cluster</div>
                        </td>
                        <td>
                          <strong>{Number(rule.action_score || 0).toFixed(2)}</strong>
                        </td>
                      </motion.tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
