# Resume-to-Job Matcher

Rank job postings for a given resume and explain each match (matched and missing skills).

## Pipeline
1. **Load and clean** resumes and job postings (`src/data.py`)
2. **Skill extraction** with a skills vocabulary (`src/skills.py`)
3. **Baseline**: TF-IDF + cosine similarity (`src/baseline.py`)
4. **Embeddings + re-ranking** with sentence-transformers (`src/embed.py`)
5. **Evaluation**: precision@k, NDCG@k (`src/evaluate.py`)
6. **Demo**: Streamlit app (`app/streamlit_app.py`)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Sample files are in `data/` (tiny, for testing). For the real project, replace them with:
- Job postings: Kaggle "LinkedIn Job Postings" or similar. Needs columns `job_id,title,description`.
- Resumes: Kaggle "Resume Dataset". Needs columns `resume_id,text`.
- Labels (for evaluation): `data/labels.csv` with `resume_id,job_id,relevance` (0 to 2). Hand-label 30-50 pairs.

## Run
```bash
python -m src.baseline          # TF-IDF baseline demo
python -m src.evaluate          # compare methods on labels.csv
streamlit run app/streamlit_app.py
```

## 6-week plan
| Week | Goal |
|------|------|
| 1 | Data collection, cleaning, EDA |
| 2 | Skill extraction, TF-IDF baseline |
| 3 | Embeddings, re-ranking |
| 4 | Evaluation, error analysis, bias check |
| 5 | Streamlit demo, explainability |
| 6 | Report, README, presentation |

## Ideas to stand out
- Bias check: swap gendered words or names in resumes and measure rank changes.
- Resume-improvement tips from skill gaps.
- Results table: TF-IDF vs embeddings vs cross-encoder.
