import json
import re
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE = Path(__file__).parent
model = joblib.load(BASE / "model.joblib")  # loaded once, at startup
vectorizer, classifier = model.named_steps["tfidf"], model.named_steps["clf"]
terms = vectorizer.get_feature_names_out()
examples = json.loads((BASE / "examples.json").read_text(encoding="utf-8"))
TOKEN = re.compile(vectorizer.token_pattern)

app = FastAPI(title="Fake Job Post Detector")


class Post(BaseModel):
    text: str = Field(max_length=50_000)


def raising_terms(text, limit=10):
    """Terms whose TF-IDF x coefficient pushed this post towards 'fake'."""
    row = vectorizer.transform([text])
    impact = row.data * classifier.coef_[0][row.indices]
    found = []
    for i in impact.argsort()[::-1]:
        term = terms[row.indices[i]]
        if impact[i] <= 0 or len(found) == limit:
            break
        if not all(word in ENGLISH_STOP_WORDS for word in term.split()):
            found.append(term)
    return found


def spans(text, wanted):
    """Character ranges of the wanted words and word pairs, tokenized like the model."""
    tokens = [(m.group().lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]
    hits = [[s, e] for w, s, e in tokens if w in wanted]
    hits += [[a[1], b[2]] for a, b in zip(tokens, tokens[1:]) if f"{a[0]} {b[0]}" in wanted]
    merged = []
    for start, end in sorted(hits):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


@app.post("/predict")
def predict(post: Post):
    text = post.text
    # Without any known word the model has nothing to judge
    if vectorizer.transform([text]).nnz == 0:
        return {"score": None, "label": None, "words": [], "spans": [], "word_count": 0}
    score = round(float(model.predict_proba([text])[0, 1]) * 100)
    words = raising_terms(text)
    return {
        "score": score,
        "label": "Low" if score < 35 else "Medium" if score < 65 else "High",
        "words": words,
        "spans": spans(text, set(words)),
        "word_count": len(TOKEN.findall(text)),
    }


@app.get("/healthz")
@app.get("/_stcore/health")
def health():  # Streamlit Cloud checks this before showing the app
    return "ok"


@app.get("/examples")
def get_examples():
    return examples


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
