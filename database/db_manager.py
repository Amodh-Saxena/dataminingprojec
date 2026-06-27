import sqlite3
import pandas as pd

class DBManager:
    def __init__(self, db_path):
        self.conn = sqlite3.connect(db_path)
        
    def init_db(self):
        # We can rely on pandas to_sql for table creation, 
        # but we might want indexes for dashboard performance.
        pass
        
    def save_dataframe(self, df: pd.DataFrame, table_name: str, index=False):
        df.to_sql(table_name, self.conn, if_exists='replace', index=index)
        
    def close(self):
        self.conn.close()
