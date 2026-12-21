import re
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_jobs(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA_DIR / "jobs.csv")
    df["text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).map(clean_text)
    return df


def load_resumes(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA_DIR / "resumes.csv")
    df["clean"] = df["text"].map(clean_text)
    return df
