import io
import sqlite3
from datetime import datetime, timedelta
import random

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. PAGE CONFIG (Must be the very first Streamlit command)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Autonomous LinkedIn Job Application Agent",
    page_icon="💼",
    layout="wide",
)

# ---------------------------------------------------------
# 2. LINKEDIN UX & CUSTOM STYLING
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #F4F2EE;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E0DFDC;
        border-top: 4px solid #0A66C2;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0DFDC;
    }
    div.stButton > button {
        background-color: #0A66C2;
        color: #FFFFFF;
        border: none;
        border-radius: 24px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
        width: 100%;
        transition: background-color 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: #004182;
        color: #FFFFFF;
    }
    .linkedin-banner {
        background: linear-gradient(135deg, #0A66C2 0%, #004182 100%);
        color: white;
        padding: 22px 26px;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(10, 102, 194, 0.18);
    }
    .linkedin-badge {
        display: inline-block;
        background-color: #FFFFFF;
        color: #0A66C2;
        font-weight: 800;
        font-size: 1.1rem;
        padding: 2px 8px;
        border-radius: 4px;
        margin-right: 10px;
        vertical-align: middle;
    }
    .job-card {
        background-color: #FFFFFF;
        border: 1px solid #E0DFDC;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.03);
    }
</style>
<div class="linkedin-banner">
    <h2 style="margin:0; color:white; font-size:1.75rem;">
        <span class="linkedin-badge">in</span>Autonomous LinkedIn Job Application Agent
    </h2>
    <p style="margin:6px 0 0 0; color:#E8F3FF; font-size:0.95rem;">
        AI-Powered Resume Matching • Dynamic Tailoring • Rate-Limited Execution • SQLite Tracking
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. SQLITE DATABASE SETUP
# ---------------------------------------------------------
DB_PATH = "job_applications.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_name TEXT,
            role TEXT,
            company TEXT,
            match_score REAL,
            status TEXT,
            applied_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_application(candidate_name, role, company, match_score, status="Applied"):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO applications (candidate_name, role, company, match_score, status, applied_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (candidate_name, role, company, round(match_score, 1), status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()

def fetch_applications():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM applications ORDER BY id DESC", conn)
    conn.close()
    return df

def clear_applications():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM applications")
    conn.commit()
    conn.close()

init_db()

# ---------------------------------------------------------
# 4. SAMPLE JOB POOL FOR AGENT SIMULATION
# ---------------------------------------------------------
SAMPLE_JOBS = {
    "Data Analyst": [
        ("Infosys", "SQL, Python, Power BI, Excel, Data Cleaning, Dashboards, KPIs"),
        ("TCS", "Python, Pandas, SQL, Reporting, Tableau, Business Intelligence"),
        ("Deloitte India", "Data Analytics, SQL, Power BI, Stakeholder Reporting, Statistics"),
        ("Accenture", "Excel, SQL, Python, ETL, Data Visualization, Forecasting"),
        ("Wipro", "Power BI, SQL Server, Python, Exploratory Data Analysis, DAX"),
    ],
    "Data Scientist": [
        ("Amazon", "Python, Machine Learning, Scikit-learn, SQL, Statistics, Deep Learning"),
        ("Flipkart", "Python, NLP, Recommendation Systems, Pandas, Feature Engineering"),
        ("Google", "Machine Learning, TensorFlow, Python, Statistics, A/B Testing"),
        ("Swiggy", "Python, Forecasting, ML Modeling, SQL, Experimentation"),
        ("ZS Associates", "Predictive Modeling, Python, SQL, Healthcare Analytics, GenAI"),
    ],
    "GenAI / ML Engineer": [
        ("Microsoft", "Python, LLMs, Prompt Engineering, RAG, FAISS, Streamlit, APIs"),
        ("NVIDIA", "Deep Learning, PyTorch, Transformers, Computer Vision, Deployment"),
        ("Fractal Analytics", "GenAI, Gemini API, LangChain, Python, Vector Databases, NLP"),
        ("Persistent Systems", "Python, FastAPI, Streamlit, LLM Agents, SQLite, Git"),
        ("Tech Mahindra", "Generative AI, NLP, Sentence-Transformers, Python, Cloud Deployment"),
    ],
}

# ---------------------------------------------------------
# 5. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Candidate & Agent Controls")
    candidate_name = st.text_input("Candidate Name", value="Candidate Profile")
    target_role = st.selectbox(
        "Primary Target Role",
        list(SAMPLE_JOBS.keys()),
        index=0,
    )
    daily_cap = st.slider("Daily Application Cap (Safe Limit)", 1, 25, 10)
    apps_per_run = st.slider("Applications per Run", 1, 10, 3)

    run_agent = st.button("🚀 Run Autonomous Agent")
    st.markdown("---")
    if st.button("🗑️ Clear Database Logs"):
        clear_applications()
        st.success("Database cleared.")
        st.rerun()

# Run simulation when button clicked
if run_agent:
    existing_df = fetch_applications()
    today_str = datetime.now().strftime("%Y-%m-%d")
    today_count = 0
    if not existing_df.empty:
        today_count = existing_df["applied_at"].str.startswith(today_str).sum()

    remaining = max(0, daily_cap - today_count)
    to_apply = min(apps_per_run, remaining)

    if to_apply == 0:
        st.warning(f"Daily safe limit ({daily_cap}/day) reached! Increase the cap to run more applications.")
    else:
        job_pool = SAMPLE_JOBS[target_role]
        selected = random.sample(job_pool, k=min(to_apply, len(job_pool)))
        for company, _ in selected:
            score = random.uniform(72.0, 96.5)
            log_application(candidate_name, target_role, company, score, status="Applied")
        st.success(f"Autonomous Agent submitted {len(selected)} application(s) for **{target_role}**!")

# ---------------------------------------------------------
# 6. KPI METRICS ROW
# ---------------------------------------------------------
df_logs = fetch_applications()
total_apps = len(df_logs)
avg_score = df_logs["match_score"].mean() if total_apps > 0 else 0.0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Applications", total_apps)
with col2:
    st.metric("Average Match Score", f"{avg_score:.1f}%")
with col3:
    st.metric("Daily Limit Cap", f"{daily_cap} / day")
with col4:
    status_label = "Ready" if total_apps < daily_cap else "Cap Reached"
    st.metric("Agent Status", status_label)

# ---------------------------------------------------------
# 7. MAIN TABS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Application Analytics",
    "✨ Resume Matcher & Tailor",
    "🗄️ Database Logs",
])

with tab1:
    st.subheader("Application Match Score Overview")
    if df_logs.empty:
        st.info("No applications logged yet. Click **Run Autonomous Agent** in the sidebar to generate sample logs.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Match Score by Company (%)**")
