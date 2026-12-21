import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import load_jobs, load_resumes


class TfidfMatcher:
    def __init__(self, job_texts):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        self.job_matrix = self.vec.fit_transform(job_texts)

    def scores(self, resume_text: str) -> np.ndarray:
        q = self.vec.transform([resume_text])
        return cosine_similarity(q, self.job_matrix).ravel()


if __name__ == "__main__":
    jobs, resumes = load_jobs(), load_resumes()
    m = TfidfMatcher(jobs["text"])
    s = m.scores(resumes.iloc[0]["clean"])
    for i in np.argsort(-s)[:5]:
        print(f"{s[i]:.3f}  {jobs.iloc[i]['title']}")
