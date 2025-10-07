import os
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def recommend_for_student(student_id, top_n=5):
    # Absolute path to DB
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DB_PATH = os.path.join(BASE_DIR, "data", "patents.db")

    # Connect to DB
    conn = sqlite3.connect(DB_PATH)
    students = pd.read_sql("SELECT * FROM students", conn)
    patents = pd.read_sql("SELECT * FROM patents", conn)
    conn.close()

    student = students[students["student_id"] == student_id].iloc[0]

    student_profile = " ".join([
        str(student["skills"]),
        str(student["interests"]),
        str(student["preferred_domain"])
    ])

    patents["text"] = patents["title"].fillna("") + " " + patents["abstract"].fillna("") + " " + patents["domain"].fillna("")

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([student_profile] + patents["text"].tolist())

    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    patents["similarity"] = similarities

    recommendations = patents.sort_values("similarity", ascending=False).head(top_n)
    return recommendations[["patent_id", "title", "abstract", "domain", "country", "similarity"]]


if __name__ == "__main__":
    student_id = "S001"
    top_recs = recommend_for_student(student_id, top_n=5)
    print(f"Top recommendations for {student_id}:\n")
    print(top_recs)
