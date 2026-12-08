import sqlite3
from datetime import datetime
from urllib.parse import quote_plus

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = "job_agent.db"

ROLE_CATALOG = [
    {"role": "Data Analyst", "skills": "python sql excel power bi tableau pandas statistics data cleaning"},
    {"role": "Junior Data Analyst", "skills": "sql python excel dashboards reporting data visualization kpi"},
    {"role": "Business Intelligence Analyst", "skills": "power bi tableau sql data modeling etl kpi reporting"},
    {"role": "Data Scientist", "skills": "python machine learning scikit-learn pandas numpy statistics nlp"},
    {"role": "Machine Learning Engineer", "skills": "python scikit-learn tensorflow pytorch model deployment ml pipelines"},
    {"role": "Data Engineer", "skills": "python sql etl pipelines data warehouse spark airflow cloud"},
    {"role": "Analytics Engineer", "skills": "sql dbt python data modeling warehousing analytics testing"},
    {"role": "Product Analyst", "skills": "sql python ab testing product metrics funnel retention experimentation"},
    {"role": "Operations Analyst", "skills": "excel sql process optimization reporting workflow metrics forecasting"},
    {"role": "Financial Data Analyst", "skills": "excel sql financial modeling forecasting variance analysis reporting"},
    {"role": "NLP / GenAI Engineer", "skills": "python llm nlp embeddings rag prompt engineering transformers"},
    {"role": "Research Analyst", "skills": "data analysis python excel market research reporting insights"},
    {"role": "Reporting Analyst", "skills": "excel power bi sql automated reports kpi dashboards"},
    {"role": "Associate Data Consultant", "skills": "sql python analytics client presentation data storytelling"},
    {"role": "AI / Data Associate", "skills": "python data preprocessing machine learning sql streamlit evaluation"},
]

SKILL_PHRASES = [
    "power bi", "data cleaning", "data visualization", "data modeling",
    "kpi reporting", "machine learning", "model deployment", "ml pipelines",
    "data warehouse", "ab testing", "product metrics", "financial modeling",
    "variance analysis", "prompt engineering", "market research", "automated reports",
    "client presentation", "data storytelling", "data preprocessing",
]

SAMPLE_COMPANIES = [
    ("TechCorp India", "Applied (Easy Apply)"),
    ("FinServe Analytics", "Applied (Easy Apply)"),
    ("CloudRetail Systems", "Queued"),
    ("InsightGrid Data", "Applied (Easy Apply)"),
    ("PulseMetrics Labs", "Applied (Easy Apply)"),
]


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_name TEXT,
            target_role TEXT,
            company TEXT,
            match_score REAL,
            status TEXT,
            applied_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_application(candidate_name, target_role, company, match_score, status):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO applications (candidate_name, target_role, company, match_score, status, applied_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            candidate_name,
            target_role,
            company,
            match_score,
            status,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


def fetch_logs():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM applications ORDER BY id DESC", conn)
    conn.close()
    return df


def recommend_linkedin_roles(resume_text, location="India", top_n=12):
    if not resume_text or not resume_text.strip():
        return []

    corpus = [resume_text] + [item["skills"] for item in ROLE_CATALOG]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(tfidf[0:1], tfidf[1:])[0]

    resume_lower = resume_text.lower()
    results = []

    for item, score in zip(ROLE_CATALOG, scores):
        matched = []
        missing = []

        for phrase in SKILL_PHRASES:
            if phrase in item["skills"]:
                if phrase in resume_lower:
                    matched.append(phrase.title())
                else:
                    missing.append(phrase.title())

        for tok in item["skills"].split():
            if not any(tok in p.lower() for p in SKILL_PHRASES):
                label = tok.upper() if tok in {"sql", "etl", "kpi", "nlp", "llm", "rag", "ai"} else tok.title()
                if tok in resume_lower:
                    matched.append(label)
                else:
                    missing.append(label)

        query = quote_plus(f"{item['role']} {location}")
        linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={query}"
        match_pct = round(min(96.0, max(35.0, float(score) * 100 + (len(matched) * 4.5))), 1)

        results.append({
            "Role": item["role"],
            "Match (%)": match_pct,
            "Matched Skills": ", ".join(matched[:5]) if matched else "General Fit",
            "Skill Gaps": ", ".join(missing[:4]) if missing else "None",
            "LinkedIn Search": linkedin_url,
        })

    results.sort(key=lambda x: x["Match (%)"], reverse=True)
    return results[:top_n]


def analyze_gaps_and_tailor(resume_text, target_role, job_description):
    combined_jd = f"{target_role} {job_description}".lower()
    resume_lower = resume_text.lower()

    gaps = []
    for phrase in SKILL_PHRASES:
        if phrase in combined_jd and phrase not in resume_lower:
            gaps.append(phrase.title())
    for tok in combined_jd.replace(",", " ").replace(".", " ").split():
        clean = tok.strip().lower()
        if clean in {"python", "sql", "excel", "power", "bi", "tableau", "pandas", "numpy", "git", "aws", "spark"}:
            label = clean.upper() if clean in {"sql", "aws"} else clean.title()
            if clean not in resume_lower and label not in gaps:
                gaps.append(label)

    if not gaps:
        gaps = ["Role-Specific KPIs"]

    top_gaps = ", ".join(gaps[:4])
    tailored_bullet = (
        f"• Executed end-to-end {target_role} workflows using Python, SQL, and data analysis to deliver "
        f"actionable insights, aligning experience with key focus areas ({top_gaps}) for measurable impact."
    )
    return gaps, tailored_bullet


def extract_resume_text(uploaded_file):
    if uploaded_file is None:
        return "Built data analytics and machine learning projects using Python, SQL, Pandas, and Power BI."

    if uploaded_file.name.lower().endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    if uploaded_file.name.lower().endswith(".pdf"):
        try:
            import pypdf
            reader = pypdf.PdfReader(uploaded_file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            return text if text else "Uploaded PDF had no extractable text."
        except ImportError:
            return "Install 'pypdf' to parse PDF files directly, or upload a .txt resume."

    return "Unsupported file format."


st.set_page_config(page_title="Autonomous LinkedIn Job Application Agent", layout="wide")
init_db()

st.title("Autonomous LinkedIn Job Application Agent")
st.caption("Resume matching, dynamic tailoring, rate-limited execution simulation, and SQLite tracking")

with st.sidebar:
    st.header("Candidate & Agent Controls")
    candidate_name = st.text_input("Candidate Name", value="Candidate Profile")
    target_role = st.selectbox("Primary Target Role", [r["role"] for r in ROLE_CATALOG], index=0)
    daily_cap = st.slider("Daily Application Cap (Safe Limit)", min_value=1, max_value=15, value=10)
    batch_count = st.slider("Applications per Run", min_value=1, max_value=daily_cap, value=min(3, daily_cap))

    if st.button("🚀 Run Autonomous Agent", use_container_width=True):
        top_matches = recommend_linkedin_roles("Python SQL Pandas Data Analysis", top_n=1)
        base_score = top_matches[0]["Match (%)"] if top_matches else 78.0
        for idx in range(batch_count):
            company, status = SAMPLE_COMPANIES[idx % len(SAMPLE_COMPANIES)]
            score = round(max(45.0, base_score - idx * 2.3), 1)
            log_application(candidate_name, target_role, company, score, status)
        st.success(f"Logged {batch_count} application(s) (Daily cap: {daily_cap}/day).")

df_logs = fetch_logs()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Applications", len(df_logs))
k2.metric("Average Match Score", f"{df_logs['match_score'].mean():.1f}%" if not df_logs.empty else "0.0%")
k3.metric("Daily Limit Cap", f"{daily_cap} / day")
k4.metric("Agent Status", "Ready")

tab1, tab2, tab3 = st.tabs(["📊 Application Analytics", "✨ Resume Matcher & Tailor", "⚙️ Database Logs"])

with tab1:
    st.subheader("Application Match Score Overview")
    if not df_logs.empty:
        fig = px.bar(
            df_logs.head(15),
            x="company",
            y="match_score",
            color="target_role",
            labels={"company": "Company", "match_score": "Match Score (%)", "target_role": "Role"},
            title="Recent Logged Applications by Match Score",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No applications logged yet. Click 'Run Autonomous Agent' in the sidebar to generate sample logs.")

with tab2:
    st.subheader("Upload Resume & Find Matching LinkedIn Roles")
    uploaded_resume = st.file_uploader("Upload Master Resume (.txt or .pdf)", type=["txt", "pdf"])
    default_resume_text = extract_resume_text(uploaded_resume)
    if uploaded_resume is not None:
        st.success(f"Loaded resume: {uploaded_resume.name}")

    resume_text = st.text_area("Resume Text", value=default_resume_text, height=140)

    col_l, col_r = st.columns([2, 1])
    with col_l:
        location_query = st.text_input("LinkedIn Location", value="India")
    with col_r:
        roles_count = st.slider("Matching Roles to Show", min_value=5, max_value=15, value=12)

    matched_roles = recommend_linkedin_roles(resume_text, location=location_query, top_n=roles_count)
    if matched_roles:
        st.dataframe(
            pd.DataFrame(matched_roles),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Match (%)": st.column_config.ProgressColumn(
                    "Match (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "LinkedIn Search": st.column_config.LinkColumn(
                    # --- LinkedIn UX & Custom Styling ---
st.markdown("""
<style>
    /* LinkedIn Feed Canvas & Cards */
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
    /* Sidebar Card Look */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0DFDC;
    }
    /* Primary LinkedIn Blue Button */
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
    /* LinkedIn Banner Header */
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
                ),
            },
        )
    else:
        st.info("Enter or upload resume text above to view matching LinkedIn roles.")

    st.divider()
    st.subheader("Dynamic Resume Bullet Tailor")
    jd_text = st.text_area(
        "Target Job Description (Optional)",
        value=f"Hiring {target_role} with strong Python, SQL, dashboarding, and analytical problem-solving skills.",
        height=100,
    )
    if st.button("✨ Generate Tailored Bullet"):
        gaps, tailored_bullet = analyze_gaps_and_tailor(resume_text, target_role, jd_text)
        st.success(f"Identified Keyword Gaps: {', '.join(gaps)}")
        st.code(tailored_bullet, language="text")

with tab3:
    st.subheader("SQLite Application Logs (`job_agent.db`)")
    if not df_logs.empty:
        st.dataframe(df_logs, use_container_width=True, hide_index=True)
    else:
        st.info("Database table is currently empty.")
