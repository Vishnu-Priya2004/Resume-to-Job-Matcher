import numpy as np

_MODEL = None


def get_model(name="sentence-transformers/all-MiniLM-L6-v2"):
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(name)
    return _MODEL


class EmbeddingMatcher:
    def __init__(self, job_texts):
        self.model = get_model()
        self.job_emb = self.model.encode(list(job_texts), normalize_embeddings=True)

    def scores(self, resume_text: str) -> np.ndarray:
        q = self.model.encode([resume_text], normalize_embeddings=True)
        return (self.job_emb @ q.T).ravel()


def rerank(resume_text, job_texts, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Optional cross-encoder re-ranking of a shortlist. Returns scores for job_texts."""
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(model_name)
    return ce.predict([(resume_text, j) for j in job_texts])
