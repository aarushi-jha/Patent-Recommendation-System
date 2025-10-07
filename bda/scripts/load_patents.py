import sqlite3
import pandas as pd
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "patents.db")
EXCEL_PATH = os.path.join(DATA_DIR, "all_patents.xlsx")  
# Load Excel
df = pd.read_excel(EXCEL_PATH)

# Connect to SQLite
conn = sqlite3.connect(DB_PATH)

# Create table
conn.execute("""
CREATE TABLE IF NOT EXISTS patents (
    patent_id TEXT PRIMARY KEY,
    title TEXT,
    abstract TEXT,
    domain TEXT,
    country TEXT,
    year INTEGER
)
""")

# Insert data
df.to_sql("patents", conn, if_exists="replace", index=False)

conn.commit()
conn.close()
print("Patents data loaded into patents.db")
