import sqlite3
import pandas as pd
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "patents.db")
EXCEL_PATH = os.path.join(DATA_DIR, "all_students.xlsx")  # <-- Excel file

# Load Excel
df = pd.read_excel(EXCEL_PATH)

# Connect to SQLite
conn = sqlite3.connect(DB_PATH)

# Create table
conn.execute("""
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name TEXT,
    skills TEXT,
    interests TEXT,
    preferred_domain TEXT,
    year_of_study INTEGER
)
""")

# Insert data
df.to_sql("students", conn, if_exists="replace", index=False)

conn.commit()
conn.close()
print("✅ Students data loaded into patents.db")
