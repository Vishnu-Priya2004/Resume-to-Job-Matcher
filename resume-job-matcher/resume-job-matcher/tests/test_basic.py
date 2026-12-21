from src.baseline import TfidfMatcher
from src.data import load_jobs, load_resumes
from src.evaluate import ndcg_at_k, precision_at_k
from src.skills import extract_skills


def test_skills():
    assert {"python", "sql"} <= extract_skills("I know Python and SQL.")


def test_metrics():
    assert precision_at_k([2, 0, 1], 2) == 0.5
    assert ndcg_at_k([2, 1, 0], 3) == 1.0


def test_tfidf_top_match():
    jobs, res = load_jobs(), load_resumes()
    s = TfidfMatcher(jobs["text"]).scores(res.iloc[1]["clean"])
    assert jobs.iloc[s.argmax()]["title"] == "Frontend Developer"
