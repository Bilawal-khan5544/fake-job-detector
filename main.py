import html
import json
import re
from pathlib import Path

import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE = Path(__file__).parent
st.set_page_config(page_title="Fake Job Post Detector")


@st.cache_resource  # load the model only once
def load():
    model = joblib.load(BASE / "model.joblib")
    examples = json.loads((BASE / "examples.json").read_text(encoding="utf-8"))
    return model, examples


model, examples = load()
vectorizer, classifier = model.named_steps["tfidf"], model.named_steps["clf"]
terms = vectorizer.get_feature_names_out()
TOKEN = re.compile(vectorizer.token_pattern)


def raising_terms(row, limit=10):
    """Words whose TF-IDF x coefficient pushed the post towards 'fake'."""
    impact = row.data * classifier.coef_[0][row.indices]
    found = []
    for i in impact.argsort()[::-1]:
        term = terms[row.indices[i]]
        if impact[i] <= 0 or len(found) == limit:
            break
        if not all(word in ENGLISH_STOP_WORDS for word in term.split()):
            found.append(term)
    return found


def highlight(text, wanted):
    tokens = [(m.group().lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]
    hits = [[s, e] for w, s, e in tokens if w in wanted]
    hits += [[a[1], b[2]] for a, b in zip(tokens, tokens[1:]) if f"{a[0]} {b[0]}" in wanted]
    merged = []
    for start, end in sorted(hits):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts, pos = [], 0
    for start, end in merged:
        parts.append(html.escape(text[pos:start]))
        parts.append(f"<mark>{html.escape(text[start:end])}</mark>")
        pos = end
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


def fill(value):
    st.session_state.post = value


st.title("Fake Job Post Detector")
st.caption("This is an estimate, not proof. A low score does not make a job safe. Never pay to apply.")

real, fake, clear = st.columns(3)
real.button("Try real example", on_click=fill, args=(examples["real"],))
fake.button("Try fake example", on_click=fill, args=(examples["fake"],))
clear.button("Clear", on_click=fill, args=("",))

text = st.text_area("Job post (press Ctrl+Enter or click outside to analyze)",
                    key="post", height=300, max_chars=50_000)

if text.strip():
    row = vectorizer.transform([text])
    if row.nnz == 0:
        st.info("No words the model recognizes yet.")
    else:
        score = round(float(model.predict_proba([text])[0, 1]) * 100)
        if score < 35:
            st.success(f"Low risk: {score}/100")
        elif score < 65:
            st.warning(f"Medium risk: {score}/100")
        else:
            st.error(f"High risk: {score}/100")
        st.progress(score)
        if len(TOKEN.findall(text)) < 30:
            st.info("Very short text, so this score is unreliable.")
        words = raising_terms(row)
        if words:
            st.subheader("Words that raised the score")
            st.write(", ".join(words))
            st.html(f"<div style='white-space:pre-wrap'>{highlight(text, set(words))}</div>")
