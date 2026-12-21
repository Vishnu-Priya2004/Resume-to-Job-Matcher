import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import streamlit as st

from src.baseline import TfidfMatcher
from src.data import clean_text, load_jobs
from src.skills import explain

st.set_page_config(page_title="Resume-to-Job Matcher")
st.title("Resume-to-Job Matcher")

method = st.sidebar.radio("Method", ["TF-IDF", "Embeddings"])
top_k = st.sidebar.slider("Top results", 3, 20, 5)

jobs_file = st.sidebar.file_uploader("Jobs CSV (job_id,title,description)", type="csv")
jobs = load_jobs(jobs_file) if jobs_file else load_jobs()


@st.cache_resource
def get_matcher(kind, texts):
    if kind == "Embeddings":
        from src.embed import EmbeddingMatcher
        return EmbeddingMatcher(texts)
    return TfidfMatcher(texts)


resume_text = st.text_area("Paste your resume text", height=250)
pdf = st.file_uploader("...or upload a PDF resume", type="pdf")
if pdf:
    from pypdf import PdfReader
    resume_text = "\n".join(p.extract_text() or "" for p in PdfReader(pdf).pages)

if st.button("Find matches") and resume_text.strip():
    clean = clean_text(resume_text)
    matcher = get_matcher(method, tuple(jobs["text"]))
    scores = matcher.scores(clean)
    for i in np.argsort(-scores)[:top_k]:
        row = jobs.iloc[i]
        ex = explain(clean, row["text"])
        with st.expander(f"{row['title']}  (score {scores[i]:.2f})"):
            st.write("**Matched skills:**", ", ".join(ex["matched"]) or "none")
            st.write("**Missing skills:**", ", ".join(ex["missing"]) or "none")
            st.write(str(row["description"])[:600] + "...")
