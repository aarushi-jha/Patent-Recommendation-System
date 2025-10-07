import os
import sqlite3
import pandas as pd
import random

# --- ABSOLUTE PATH FIX ---
# 1. Get the directory of the currently executing script (scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Go up one level (..) to the root folder and then down into the data folder
DB_PATH = os.path.join(SCRIPT_DIR, "..", "data", "patents.db") 

def load_data(table_name):
    # Use the pre-calculated absolute path
    if not os.path.exists(DB_PATH):
        print(f"Error: Database file not found at {DB_PATH}. Please check the path.")
        return pd.DataFrame()
        
    # All connections must use the absolute path
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    except pd.io.sql.DatabaseError as e:
        print(f"Error reading table '{table_name}': {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

def clear_and_create_table(conn):
    cur = conn.cursor()
    
    print("1. Creating/Ensuring 'student_patent_relevance' table exists...")
    cur.execute("""
    CREATE TABLE IF NOT EXISTS student_patent_relevance (
        student_id TEXT,
        patent_id TEXT,
        is_relevant INTEGER,
        PRIMARY KEY (student_id, patent_id)
    )
    """)
    conn.commit()
    
    print("2. Clearing old ground truth data from 'student_patent_relevance'...")
    cur.execute("DELETE FROM student_patent_relevance")
    conn.commit()
    print("   -> Data cleared successfully.")
    
    cur.execute("SELECT COUNT(*) FROM student_patent_relevance")
    count = cur.fetchone()[0]
    print(f"   -> Verification: Table now contains {count} records.")
    
    return cur

def synthesize_ground_truth(students_df, patents_df, num_relevant=3):
    # Connect using the guaranteed absolute path
    conn = sqlite3.connect(DB_PATH)
    cur = clear_and_create_table(conn)

    print(f"3. Synthesizing ground truth: marking {num_relevant} domain-matched patents as relevant for each student.")
    relevance_data = []
    
    random.seed(42) 
    
    for index, student in students_df.iterrows():
        student_id = student.get('student_id')
        preferred_domain = student.get('preferred_domain')
        
        if not student_id or not preferred_domain:
            continue
            
        domain_patents = patents_df[patents_df['domain'] == preferred_domain]
        
        if len(domain_patents) > 0:
            relevant_patents = random.sample(domain_patents['patent_id'].tolist(), min(num_relevant, len(domain_patents)))
            
            for patent_id in relevant_patents:
                relevance_data.append((student_id, patent_id, 1))

    print(f"4. Inserting {len(relevance_data)} relevance records into the database...")
    if relevance_data:
        try:
            # FIX: Use INSERT OR IGNORE to skip internal duplicates and complete the operation
            cur.executemany(
                "INSERT OR IGNORE INTO student_patent_relevance (student_id, patent_id, is_relevant) VALUES (?, ?, ?)",
                relevance_data
            )
            conn.commit()
            print("✅ Ground truth relevance data has been successfully synthesized.")
        except Exception as e:
             # Catching general Exception here for ultimate robustness, though IntegrityError is expected
             print(f"‼️ FATAL ERROR: An unexpected error occurred during insertion: {e}")
    else:
        print("No relevance data was synthesized. Check your input data.")
        
    conn.close()


if __name__ == "__main__":
    print("--- Ground Truth Synthesis Script ---")
    
    students = load_data("students")
    patents = load_data("patents")
    
    if students.empty or patents.empty:
        print("Failed to load students or patents data. Cannot synthesize ground truth.")
    else:
        synthesize_ground_truth(students, patents, num_relevant=3)
        
    print("--- Script Finished ---")
