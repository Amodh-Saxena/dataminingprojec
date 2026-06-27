import yaml
import pandas as pd
import ollama

class RuleNarrator:
    def __init__(self, config):
        self.model_name = config["llm"]["model_name"]
        self.system_prompt = (
            "You are a senior retail category manager with 15 years experience at Walmart and Tesco. "
            "You speak in concrete, action-oriented terms. Never say 'it appears' or 'this suggests'. Be direct."
        )

    def generate_narratives(self, db_manager):
        print(f"Generating narratives via local Ollama ({self.model_name})...")
        
        query = """
        SELECT r.rule_id, r.antecedent, r.consequent, r.confidence, r.lift, r.utility_support,
               l.lifecycle_label, f.predicted_confidence, rk.ranked_score
        FROM raw_rules r
        JOIN rule_lifecycle l ON r.rule_id = l.rule_id
        JOIN rule_forecasts f ON r.rule_id = f.rule_id
        JOIN ranked_rules rk ON r.rule_id = rk.rule_id
        WHERE r.window_start = (SELECT MAX(window_start) FROM raw_rules)
        ORDER BY rk.ranked_score DESC
        LIMIT 50
        """
        
        try:
            top_rules = pd.read_sql(query, db_manager.conn)
        except Exception as e:
            print(f"Error querying DB for narration: {e}")
            return
            
        narratives = []
        for _, row in top_rules.iterrows():
            user_prompt = f"""
            Market basket analysis finding:
            
            Rule: {row['antecedent']} -> {row['consequent']}
            Current confidence: {row['confidence']:.1%}
            Current lift: {row['lift']:.2f}x
            Utility-weighted support: {row['utility_support']:.4f}
            Lifecycle: {row['lifecycle_label']}
            Ranking score: {row['ranked_score']:.3f}
            """
            
            try:
                response = ollama.chat(model=self.model_name, messages=[
                    {'role': 'system', 'content': self.system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ])
                narrative = response['message']['content']
            except Exception as e:
                narrative = f"Failed to generate narrative: {e}"
                
            narratives.append({'rule_id': row['rule_id'], 'narrative': narrative})
            
        narratives_df = pd.DataFrame(narratives)
        db_manager.save_dataframe(narratives_df, "rule_narratives")
        print("Narratives saved to database.")

