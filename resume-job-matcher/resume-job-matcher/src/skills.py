import re

# Extend this list (or load from a file such as ESCO / O*NET) for the real project.
SKILLS = [
    "python", "sql", "java", "javascript", "c++", "r", "excel", "tableau", "power bi",
    "machine learning", "deep learning", "nlp", "computer vision", "statistics",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "spark", "hadoop",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "flask", "django",
    "streamlit", "data visualization", "a/b testing", "etl", "airflow", "react",
]


def extract_skills(text: str, vocab=SKILLS) -> set:
    text = text.lower()
    found = set()
    for s in vocab:
        if re.search(r"(?<![a-z0-9+#])" + re.escape(s) + r"(?![a-z0-9+#])", text):
            found.add(s)
    return found


def explain(resume_text: str, job_text: str) -> dict:
    r, j = extract_skills(resume_text), extract_skills(job_text)
    return {"matched": sorted(r & j), "missing": sorted(j - r)}
