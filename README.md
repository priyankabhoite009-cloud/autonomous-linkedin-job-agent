# Autonomous LinkedIn Job Application Agent (capstone)

## Setup
```
pip install streamlit playwright pdfplumber python-docx pytest
playwright install chromium
```

## Run
1. `streamlit run app.py` -> create a profile, upload resume, save screening answers, view recommended roles, tailor to a JD.
2. `python run_agent.py --user "<name>" --cap 10` -> opens a browser; log in to LinkedIn manually once.
   Default is **assisted mode**: you review each filled form and submit. `--auto` submits without review (your risk).
3. Reports: `reports/<user>_<date>.csv` and `.html` (also in the Streamlit "Report" tab).

## Module map
| File | Role |
|---|---|
| db.py | SQLite: jobs, applications, daily counts |
| profiles.py | Multi-user JSON profiles + screening answers |
| resume_parser.py | PDF/DOCX/TXT -> skills, sections, bullets |
| recommender.py | Scores 16 entry-level data titles, returns 10-15 |
| tailor.py | Keyword alignment, reorder only, reports gaps (no fabrication) |
| screening.py | Question -> stored answer; unsure = skip and log |
| rate_limiter.py | Hard cap 15/day, randomized pacing |
| applicator.py | Playwright flow; stops on checkpoint/CAPTCHA; selectors in one dict |
| reporter.py | End-of-session CSV/HTML |
| test_core.py | Unit tests (`pytest -q`) |

## Before your demo
- Verify/adjust `SELECTORS` in applicator.py against the live LinkedIn UI (not tested here).
- Test with `--cap 1` in assisted mode first.
