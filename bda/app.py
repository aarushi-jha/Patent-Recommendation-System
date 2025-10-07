import os
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import random 
from collections import defaultdict 

# --- Configuration and Global Variables (Model Training/Caching) ---
DB_PATH = os.path.join("data", "patents.db")
GLOBAL_VECTORIZER = None 
GLOBAL_PATENT_TEXTS = None 
PATENTS_DF_FULL = None 

# ===================== Data Loading and Preprocessing ===================== 
@st.cache_data
def load_patents():
    """Loads and caches patents data."""
    global PATENTS_DF_FULL
    if PATENTS_DF_FULL is None:
        conn = sqlite3.connect(DB_PATH)
        PATENTS_DF_FULL = pd.read_sql("SELECT * FROM patents", conn)
        conn.close()
    return PATENTS_DF_FULL.copy()

@st.cache_data
def load_students():
    """Loads students data."""
    conn = sqlite3.connect(DB_PATH)
    students = pd.read_sql("SELECT * FROM students", conn)
    conn.close()
    return students

# ===================== Evaluation Metric Functions (TEST) ===================== 

def precision_at_k(recommended_list, liked_set, k):
    """Calculates Precision@K based on liked patents."""
    recommended_k = set(recommended_list[:k])
    return len(recommended_k.intersection(liked_set)) / k if k > 0 else 0.0

def recall_at_k(recommended_list, liked_set, k):
    """Calculates Recall@K based on liked patents."""
    if not liked_set:
        return 0.0
    recommended_k = set(recommended_list[:k])
    return len(recommended_k.intersection(liked_set)) / len(liked_set)

def calculate_evaluation_metrics(recommendations, liked_set, student):
    """
    Calculates standard and proxy evaluation metrics based ONLY on the 
    'recommendations' list provided (which will be the Top 5 for P@5, R@5).
    """
    k = len(recommendations)
    recommended_patent_ids = recommendations['patent_id'].tolist()
    metrics = {}
    
    # Standard Metrics 
    metrics['Precision@K'] = precision_at_k(recommended_patent_ids, liked_set, k)
    metrics['Recall@K'] = recall_at_k(recommended_patent_ids, liked_set, k)

    # Proxy Metric
    metrics['Average Similarity Score'] = recommendations['similarity'].mean() if not recommendations.empty else 0.0
    
    return recommendations, metrics

# ===================== Recommender Logic (TRAIN/USE) ===================== 

def recommend_for_student_content_based(student, patents):
    """Calculates similarity using TF-IDF and returns the full ranked list."""
    global GLOBAL_VECTORIZER, GLOBAL_PATENT_TEXTS
    patents_copy = patents.copy()
    
    # --- 1. TRAIN / CACHE VECTORIZER (Model Training) ---
    if PATENTS_DF_FULL is None or GLOBAL_VECTORIZER is None:
        patents_copy["text"] = patents_copy["title"].fillna("") + " " + patents_copy["abstract"].fillna("") + " " + patents_copy["domain"].fillna("")
        
        GLOBAL_PATENT_TEXTS = patents_copy["text"].tolist()
        GLOBAL_VECTORIZER = TfidfVectorizer(stop_words="english")
        GLOBAL_VECTORIZER.fit(GLOBAL_PATENT_TEXTS)
    
    # Ensure the 'text' column exists in the copy for the current run
    if 'text' not in patents_copy.columns:
         patents_copy["text"] = patents_copy["title"].fillna("") + " " + patents_copy["abstract"].fillna("") + " " + patents_copy["domain"].fillna("")
        
    # --- 2. VECTORIZE STUDENT PROFILE (Model Usage) ---
    student_profile = " ".join([
        str(student["skills"]), str(student["interests"]), str(student["preferred_domain"])
    ])
    
    student_vec = GLOBAL_VECTORIZER.transform([student_profile])
    patent_matrix = GLOBAL_VECTORIZER.transform(GLOBAL_PATENT_TEXTS)

    # --- 3. CALCULATE SIMILARITIES ---
    similarities = cosine_similarity(student_vec, patent_matrix).flatten()
    patents_copy["similarity"] = similarities 

    # --- 4. RETURN RECOMMENDATIONS ---
    recommendations = patents_copy.sort_values("similarity", ascending=False)
    
    return recommendations

def recommend_for_student_by_username(username, k_metrics=5, n_display=10):
    """
    Generates the full ranked list, returns Top N for display, and calculates 
    metrics based on Top K.
    """
    conn = sqlite3.connect(DB_PATH)
    student_data = pd.read_sql("SELECT * FROM students WHERE LOWER(username)=?", conn, params=(username.lower(),))
    conn.close()
    
    if student_data.empty:
        raise ValueError(f"Student with username '{username}' not found.")
        
    student = student_data.iloc[0]
    patents = load_patents()

    # 1. Get content-based recommendations (Full Ranked List)
    full_recommended_df = recommend_for_student_content_based(student, patents)
    
    # 2. Get User's Current Feedback 
    feedback = st.session_state.user_feedback.get(student['student_id'], {'liked': set(), 'disliked': set()})
    liked_set = feedback['liked'] 

    # 3. Define the list for METRIC calculation (Top K)
    recommended_for_metrics = full_recommended_df.head(k_metrics).copy()
    
    # 4. Define the list for DISPLAY (Top N)
    recommended_for_display = full_recommended_df.head(n_display).copy()

    # 5. Calculate metrics (using only the Top K list)
    _, metrics = calculate_evaluation_metrics(recommended_for_metrics, liked_set, student)

    return recommended_for_display, student, metrics

# ===================== Global Model Evaluation for Home Tab (TEST) ===================== 

@st.cache_data(show_spinner="Calculating Global Model Performance...")
def evaluate_global_model(students_df, patents_df, k=5, sample_size=10):
    """
    Evaluates the model's performance over a sample of students using 
    student's preferred_domain as a simulated 'ground truth'.
    """
    if students_df.empty:
        return {'Precision@K': 0.0, 'Recall@K': 0.0, 'Average Similarity Score': 0.0}

    if len(students_df) > sample_size:
        students_sample = students_df.sample(sample_size, random_state=42)
    else:
        students_sample = students_df
        
    all_metrics = defaultdict(list)
    
    for _, student in students_sample.iterrows():
        # 1. Generate full ranked recommendations
        full_recommended_df = recommend_for_student_content_based(student, patents_df)
        
        # 2. Synthesize Ground Truth (LIKED SET) for evaluation
        # A patent is 'liked' if it belongs to the student's preferred_domain.
        liked_set = set(patents_df[patents_df['domain'] == student['preferred_domain']]['patent_id'].tolist())
        
        # 3. Get Top K list
        recommended_for_metrics = full_recommended_df.head(k).copy()
        
        # 4. Calculate metrics
        _, metrics = calculate_evaluation_metrics(recommended_for_metrics, liked_set, student)
        
        all_metrics['Precision@K'].append(metrics['Precision@K'])
        all_metrics['Recall@K'].append(metrics['Recall@K'])
        all_metrics['Average Similarity Score'].append(metrics['Average Similarity Score'])
        
    # Aggregate (Average) the results
    avg_metrics = {
        'Precision@K': np.mean(all_metrics['Precision@K']) if all_metrics['Precision@K'] else 0.0,
        'Recall@K': np.mean(all_metrics['Recall@K']) if all_metrics['Recall@K'] else 0.0,
        'Average Similarity Score': np.mean(all_metrics['Average Similarity Score']) if all_metrics['Average Similarity Score'] else 0.0
    }
    
    return avg_metrics


# ===================== Feedback Handling =====================

def feedback_button_logic(student_id, patent_id, action):
    """
    Updates session state with user feedback.
    """
    
    if student_id not in st.session_state.user_feedback:
        st.session_state.user_feedback[student_id] = {'liked': set(), 'disliked': set()}

    if action == 'like':
        st.session_state.user_feedback[student_id]['liked'].add(patent_id)
        if patent_id in st.session_state.user_feedback[student_id]['disliked']:
             st.session_state.user_feedback[student_id]['disliked'].remove(patent_id)
             
    elif action == 'dislike':
        st.session_state.user_feedback[student_id]['disliked'].add(patent_id)
        if patent_id in st.session_state.user_feedback[student_id]['liked']:
             st.session_state.user_feedback[student_id]['liked'].remove(patent_id)


# ===================== SETUP AND UI INITIALIZATION ===================== 

def initialize_app_state():
    """Initializes DB connections and Streamlit session state."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # Ensure 'username' column exists
    cur.execute("PRAGMA table_info(students)")
    columns = [col[1] for col in cur.fetchall()]
    if "username" not in columns:
        cur.execute("ALTER TABLE students ADD COLUMN username TEXT")
    conn.commit()
    conn.close()
    
    if 'user_feedback' not in st.session_state:
        st.session_state.user_feedback = {}
    
    if 'current_student_id' not in st.session_state:
        st.session_state['current_student_id'] = None
    if 'current_username' not in st.session_state:
        st.session_state['current_username'] = None

def setup_data_and_ids():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # Normalize student IDs and ensure unique usernames
    cur.execute("SELECT student_id FROM students ORDER BY student_id")
    ids = [sid for (sid,) in cur.fetchall()]
    for new_id, old_id in enumerate(ids, start=1):
        cur.execute("UPDATE students SET student_id=? WHERE student_id=?", (f"S{new_id:03d}", old_id))
    conn.commit()

    cur.execute("SELECT student_id, name, username FROM students")
    for sid, name, uname in cur.fetchall():
        if not uname or uname.strip() == "":
            base_uname = name.lower().replace(" ", "_").split()[0]
            candidate = base_uname
            counter = 1
            while cur.execute("SELECT COUNT(*) FROM students WHERE LOWER(username)=?", (candidate.lower(),)).fetchone()[0] > 0:
                candidate = f"{base_uname}_{counter}"
                counter += 1
            cur.execute("UPDATE students SET username=? WHERE student_id=?", (candidate, sid))
    conn.commit()
    conn.close()
    load_patents() 

# Run setup once
setup_data_and_ids()
initialize_app_state() 

st.set_page_config(page_title="Dormant Patent Recommender", layout="wide")
st.title("📊 Dormant Patent Recommender System")

# Define the two tabs
tab1, tab2 = st.tabs(["🏠 Home - Model Overview", "🎓 Student Portal"])

# --- TAB 1: Home (Model Metrics & Charts) ---
with tab1:
    st.header("Dataset Overview (Trained Data)")
    
    try:
        patents = load_patents()
        students = load_students()
        
        st.write(f"**Total Patents:** {len(patents)} | **Total Students:** {len(students)}")
        
        # --- Dataset Overview Charts ---
        
        # Bar Charts
        patent_counts = patents["domain"].value_counts().reset_index()
        patent_counts.columns = ["Domain", "Count"]
        fig1 = px.bar(patent_counts, x="Domain", y="Count",
                      labels={"Domain": "Domain", "Count": "Number of Patents"},
                      title="Patents by Domain")

        year_counts = students["year_of_study"].value_counts().sort_index().reset_index()
        year_counts.columns = ["Year", "Count"]
        fig2 = px.bar(year_counts, x="Year", y="Count",
                      labels={"Year": "Year of Study", "Count": "Number of Students"},
                      title="Students by Year of Study")

        col_left, col_right = st.columns(2)
        with col_left:
             st.plotly_chart(fig1, use_container_width=True)
        with col_right:
             st.plotly_chart(fig2, use_container_width=True)

        # Pie Charts
        st.subheader("Distribution")
        
        col_pie_left, col_pie_right = st.columns(2)
        with col_pie_left:
            fig_pie_patents = px.pie(patent_counts, names='Domain', values='Count',
                                     title='Patents Distribution by Domain')
            st.plotly_chart(fig_pie_patents, use_container_width=True)

        with col_pie_right:
            fig_pie_students = px.pie(year_counts, names='Year', values='Count',
                                      title='Students Distribution by Year of Study')
            st.plotly_chart(fig_pie_students, use_container_width=True)
            
        st.markdown("---") 
        
        # --- Global Model Evaluation Metrics (SHIFTED DOWN) ---
        st.header("Global Model Performance Overview (K=5)")
        
        # Calculate metrics for a sample of students (max 50)
        global_metrics = evaluate_global_model(students, patents, k=5, sample_size=min(50, len(students)))
        
        st.markdown("**Aggregated Metrics (Simulated)**: Calculated by averaging results across a sample of students. For this demonstration, a 'liked' patent is simulated as one matching the student's *Preferred Domain* (i.e., the ground truth is derived from the training data properties).")
        
        met_col1, met_col2, met_col3 = st.columns(3) 
        
        with met_col1:
            st.metric(label="Average Precision@5", 
                      value=f"{global_metrics['Precision@K']:.3f}")
        
        with met_col2:
            st.metric(label="Average Recall@5", 
                      value=f"{global_metrics['Recall@K']:.3f}")
        
        with met_col3:
            st.metric(label="Average Similarity Score (Top 5)", 
                      value=f"{global_metrics['Average Similarity Score']:.4f}")

            
    except Exception as e:
        st.error(f"Failed to load dashboard data or generate charts: {e}")


# --- TAB 2: Student Portal (Integrated Metrics) ---
with tab2:
    st.header("Student Login / Create Profile")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    action = st.radio("Choose Action", ["Login", "Create Account"])
    
    current_username = st.session_state.current_username
    current_student_id = st.session_state.current_student_id

    # CREATE ACCOUNT logic
    if action == "Create Account":
        st.subheader("Create New Student Profile")
        name = st.text_input("Name", key='new_name')
        username = st.text_input("Choose a Username", key='new_username')
        skills = st.text_input("Skills (comma separated)", key='new_skills')
        interests = st.text_input("Interests (comma separated)", key='new_interests')
        
        temp_patents = load_patents()
        preferred_domain = st.selectbox("Preferred Domain", temp_patents["domain"].unique(), key='new_domain')
        year_of_study = st.selectbox("Year of Study", [1, 2, 3, 4], key='new_year')
        
        if st.button("Create Profile"):
            cur.execute("SELECT COUNT(*) FROM students WHERE LOWER(username)=?", (username.lower(),))
            if cur.fetchone()[0] > 0:
                st.error("Username already taken. Choose another.")
            elif not username.strip():
                 st.error("Username cannot be empty.")
            else:
                cur.execute("SELECT MAX(CAST(SUBSTR(student_id, 2) AS INTEGER)) FROM students")
                max_id = cur.fetchone()[0]
                max_id = int(max_id) if max_id is not None else 0
                new_id = f"S{max_id + 1:03d}"

                cur.execute(
                    "INSERT INTO students (student_id, name, username, skills, interests, preferred_domain, year_of_study) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (new_id, name, username, skills, interests, preferred_domain, year_of_study)
                )
                conn.commit()
                st.success(f"Profile created! Your Username is **{username}**")
                st.session_state.current_username = username
                st.session_state.current_student_id = new_id


    # LOGIN logic
    elif action == "Login":
        st.subheader("Login with Username")
        username_input = st.text_input("Enter your Username", key='login_username')
        if st.button("Login", key='login_btn'):
            cur.execute("SELECT username, student_id FROM students WHERE LOWER(username)=?", (username_input.lower(),))
            result = cur.fetchone()
            if result:
                st.session_state.current_username = result[0] 
                st.session_state.current_student_id = result[1]
                st.success(f"Logged in as **{st.session_state.current_username}**")
            else:
                st.error("Username not found. Please check or create an account.")
    
    
    # Re-fetch from session state after interaction
    current_username = st.session_state.current_username
    current_student_id = st.session_state.current_student_id

    # SHOW RECOMMENDATIONS AND METRICS
    if current_username:
        try:
            recommended_display, student, metrics = recommend_for_student_by_username(current_username, k_metrics=5, n_display=10)
        except ValueError as e:
            st.error(e)
            st.session_state.current_username = None 
            st.session_state.current_student_id = None
            current_username = None 
            
        if current_username:
            st.write("### Your Profile")
            st.markdown(f"""
**Name:** {student['name']}  
**Username:** {student['username']}  
**Skills:** {student['skills']}  
**Interests:** {student['interests']}  
**Preferred Domain:** {student['preferred_domain']}  
**Year of Study:** {student['year_of_study']}
""")

            # Display Evaluation Metrics (K=5)
            st.write("### Evaluation Metrics (K=5) - Calculated on Top 5 Patents")
            st.markdown("*(Metrics dynamically change based on your **Like/Dislike** feedback below.)*")
            col1, col2, col3 = st.columns(3) 
            
            with col1:
                st.metric(label="Precision@5", 
                          value=f"{metrics['Precision@K']:.2f}",
                          help="Proportion of the **Top 5** recommended patents you have explicitly LIKED.")
            
            with col2:
                st.metric(label="Recall@5", 
                          value=f"{metrics['Recall@K']:.2f}",
                          help="Proportion of **all** patents you have LIKED that appear in the **Top 5** list.")
            
            with col3:
                st.metric(label="Avg Similarity Score (Top 5)", 
                          value=f"{metrics['Average Similarity Score']:.4f}",
                          help="Average content similarity for the **Top 5** patents.")

            st.write("### Recommended Patents (Showing Top 10)")
            
            # Fetch BOTH liked and disliked sets for display status
            feedback = st.session_state.user_feedback.get(student['student_id'], {'liked': set(), 'disliked': set()})
            liked_set = feedback['liked']
            disliked_set = feedback['disliked']
            
            for index, row in recommended_display.iterrows():
                patent_id = row['patent_id']
                is_liked = patent_id in liked_set
                is_disliked = patent_id in disliked_set 
                
                rank_status = f"Rank {index + 1}"
                if index >= 5:
                    rank_status = f"Rank {index + 1} (Next 5)"

                like_key = f"like_{patent_id}"
                dislike_key = f"dislike_{patent_id}"
                
                # Display patent details (Title, Domain, Similarity)
                st.markdown(f"**{row['title']}** ({rank_status}, ID: {patent_id}, Domain: {row['domain']})")
                st.write(f"Similarity: {row['similarity']:.4f}")
                
                # Create columns for the buttons
                btn_col1, btn_col2 = st.columns([1, 10])
                
                with btn_col1:
                    like_label = "✅ Liked" if is_liked else "👍 Like"
                    st.button(
                        like_label, 
                        key=like_key, 
                        on_click=feedback_button_logic, 
                        args=(student['student_id'], patent_id, 'like')
                    )
                with btn_col2:
                    dislike_label = "❌ Disliked" if is_disliked else "👎 Dislike" 
                    st.button(
                        dislike_label, 
                        key=dislike_key, 
                        on_click=feedback_button_logic, 
                        args=(student['student_id'], patent_id, 'dislike')
                    )
                st.markdown("---")


            # Download button for the recommended list (now Top 10)
            csv = recommended_display[["patent_id", "title", "domain", "country", "similarity"]].to_csv(index=False)
            st.download_button(
                "⬇️ Download Top 10 Recommendations",
                data=csv,
                file_name=f"recommendations_{student['username']}_top10.csv",
                mime="text/csv"
            )

    conn.close()