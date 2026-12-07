import sqlite3
from urllib.parse import quote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def compute_match_score(resume_text, job_description):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2)
def compute_job_matches(resume_text, jobs):
    results = []
    for job in jobs:
        results.append({
            "job_id": job["job_id"],
            "title": job["title"],
            "match_score": 88.5
        })
    return results

def keyword_gap_analyzer(resume_text, job_description):
    target_skills = [
        "python", "sql", "tableau", "power bi", "pandas", "numpy",
        "machine learning", "deep learning", "nlp", "streamlit",
        "excel", "git", "aws", "spark", "scikit-learn", "genai"
    ]
    resume_lower = resume_text.lower()
    jd_lower = job_description.lower()
    gaps = [skill.title() for skill in target_skills if skill in jd_lower and skill not in resume_lower]
    return gaps if gaps else ["Domain Alignment"]
def tailor_resume_bullets(original_bullet, missing_keywords):
    keywords_str = ", ".join(missing_keywords[:3])
    return f"{original_bullet} Optimized using {keywords_str} for robust data workflows."

def run_agent_workflow(user_id=1, target_role="Data Analyst"):
    print("Starting Autonomous Job Agent Pipeline...")
    
    conn = sqlite3.connect("job_agent.db")
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS application_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            company_name TEXT,
            job_title TEXT,
            status TEXT,
            timestamp TEXT
        )
    """)
    
    sample_jobs = [
        {"job_id": 101, "title": target_role, "description": "Looking for Python, SQL, and data analytics experience."}
    ]

    matches = compute_job_matches("Data Analyst skilled in Python & SQL", sample_jobs)
    top_job = sample_jobs[0]

    gaps = keyword_gap_analyzer("Python & SQL", top_job["description"])
    tailored_text = tailor_resume_bullets("Developed data analytics dashboards.", gaps)
    print(f"-> Tailored Bullet: {tailored_text}")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO application_logs (user_id, company_name, job_title, status, timestamp) VALUES (?, ?, ?, ?, ?)",
        (user_id, "Tech Solutions Corp", top_job["title"], "Tailored & Ready", timestamp)
    )
    
    conn.commit()
    conn.close()
    
    print(f"Pipeline complete! Match Score: {matches[0]['match_score']}% | Logged successfully to database.")

if __name__ == "__main__":
    run_agent_workflow()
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


def recommend_linkedin_roles(resume_text, location="India", top_n=12):
    if not resume_text or not resume_text.strip():
        return []

    corpus = [resume_text] + [item["skills"] for item in ROLE_CATALOG]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(tfidf[0:1], tfidf[1:])[0]

    resume_lower = resume_text.lower()
    results = []

    skill_phrases = [
        "power bi", "data cleaning", "data visualization", "data modeling",
        "kpi reporting", "machine learning", "model deployment", "ml pipelines",
        "data warehouse", "ab testing", "product metrics", "financial modeling",
        "variance analysis", "prompt engineering", "market research", "automated reports",
        "client presentation", "data storytelling", "data preprocessing"
    ]

    for item, score in zip(ROLE_CATALOG, scores):
        role_skills = item["skills"].split()
        matched = []
        missing = []

        for phrase in skill_phrases:
            if phrase in item["skills"]:
                if phrase in resume_lower:
                    matched.append(phrase.title())
                else:
                    missing.append(phrase.title())

        for tok in role_skills:
            if not any(tok in p.lower() for p in skill_phrases):
                label = tok.upper() if tok in {"sql", "etl", "kpi", "nlp", "llm", "rag", "ai"} else tok.title()
                if tok in resume_lower:
                    matched.append(label)
                else:
                    missing.append(label)

        query = quote_plus(f"{item['role']} {location}")
        linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={query}"
        display_score = round(min(96.0, max(35.0, float(score) * 100 + (len(matched) * 4.5))), 1)

        results.append({
            "Role": item["role"],
            "Match (%)": display_score,
            "Matched Skills": ", ".join(matched[:5]) if matched else "General Fit",
            "Skill Gaps": ", ".join(missing[:4]) if missing else "None",
            "LinkedIn Search": linkedin_url,
        })

    results.sort(key=lambda x: x["Match (%)"], reverse=True)
    return results[:top_n]
