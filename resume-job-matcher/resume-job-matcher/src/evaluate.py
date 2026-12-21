import numpy as np
import pandas as pd

from .baseline import TfidfMatcher
from .data import DATA_DIR, load_jobs, load_resumes


def precision_at_k(rels, k):
    return float(np.mean(np.asarray(rels)[:k] > 0))


def ndcg_at_k(rels, k):
    rels = np.asarray(rels, dtype=float)
    gains = (2 ** rels[:k] - 1) / np.log2(np.arange(2, min(k, len(rels)) + 2))
    ideal = np.sort(rels)[::-1][:k]
    igains = (2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))
    return float(gains.sum() / igains.sum()) if igains.sum() > 0 else 0.0


def evaluate(matcher, jobs, resumes, labels, k=3):
    p, n = [], []
    for rid, grp in labels.groupby("resume_id"):
        text = resumes.loc[resumes.resume_id == rid, "clean"].iloc[0]
        s = matcher.scores(text)
        score_by_job = dict(zip(jobs["job_id"], s))
        ranked = grp.assign(score=grp["job_id"].map(score_by_job)).sort_values("score", ascending=False)
        p.append(precision_at_k(ranked["relevance"], k))
        n.append(ndcg_at_k(ranked["relevance"], k))
    return {"precision@k": np.mean(p), "ndcg@k": np.mean(n)}


if __name__ == "__main__":
    jobs, resumes = load_jobs(), load_resumes()
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    results = {"tfidf": evaluate(TfidfMatcher(jobs["text"]), jobs, resumes, labels)}
    try:
        from .embed import EmbeddingMatcher
        results["embeddings"] = evaluate(EmbeddingMatcher(jobs["text"]), jobs, resumes, labels)
    except Exception as e:  # model download may be unavailable offline
        print("Skipping embeddings:", e)
    print(pd.DataFrame(results).T.round(3))
