import html
import json
import re

import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Fake Job Post Detector")


@st.cache_resource
def load_files():
    model = joblib.load("model.joblib")
    with open("examples.json", encoding="utf-8") as f:
        examples = json.load(f)
    return model, examples


model, examples = load_files()
vectorizer = model[0]
classifier = model[1]
words_list = vectorizer.get_feature_names_out()


def suspicious_words(text):
    row = vectorizer.transform([text])
    # how much each word pushed the result towards "fake"
    impact = row.data * classifier.coef_[0][row.indices]

    result = []
    for i in impact.argsort()[::-1]:
        word = words_list[row.indices[i]]
        if impact[i] <= 0 or len(result) == 10:
            break
        # skip things like "of the"
        if not all(w in ENGLISH_STOP_WORDS for w in word.split()):
            result.append(word)
    return result


def highlight(text, words):
    # longest first, so "data entry" is matched before "data"
    patterns = []
    for word in sorted(words, key=len, reverse=True):
        patterns.append(r"\W+".join(re.escape(w) for w in word.split()))
    regex = re.compile(r"\b(" + "|".join(patterns) + r")\b", re.IGNORECASE)

    parts = regex.split(text)
    for i, part in enumerate(parts):
        parts[i] = html.escape(part)
        if i % 2 == 1:  # odd items are the matches
            parts[i] = f"<mark>{parts[i]}</mark>"
    return "".join(parts)


def set_text(value):
    st.session_state.job_text = value


st.html("""<style>
.stApp {background:#f2f4fa; color:#14213d}
header[data-testid="stHeader"] {background:transparent}
.block-container {max-width:860px; padding-top:3.5rem}
.hero {background:linear-gradient(135deg,#1f2a6d,#4153c4); color:#fff; border-radius:20px; padding:34px 20px; text-align:center}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.8rem,6vw,2.7rem)}
.hero p {margin:8px 0 0; opacity:.92}
.stApp textarea {background:#fff; color:#14213d; caret-color:#14213d; font-size:1rem}
.stApp label p {color:#14213d; font-weight:700}
.stButton button {width:100%; min-height:46px; border-radius:999px; font-weight:600; background:#fff; color:#2b3a8f; border:2px solid #2b3a8f}
.stButton button[kind="primary"] {background:#2b3a8f; color:#fff}
.card {background:#fff; color:#14213d; border:1px solid #dde2ee; border-radius:18px; padding:22px; box-shadow:0 10px 28px #14213d14; margin-bottom:6px}
.card h3 {color:#14213d; font-size:1.05rem; margin:0 0 10px; padding:0}
.result {display:flex; flex-wrap:wrap; gap:24px; align-items:center; justify-content:center}
.ring {width:160px; height:160px; border-radius:50%; display:grid; place-items:center}
.ring div {width:128px; height:128px; border-radius:50%; background:#fff; display:grid; place-content:center; text-align:center; font-size:2.8rem; font-weight:800; line-height:1}
.ring small {display:block; font-size:.8rem; font-weight:400; color:#5b6784}
.info {flex:1; min-width:220px}
.info b {font-size:1.6rem}
.chip {display:inline-block; background:#ffe066; color:#14213d; border-radius:999px; padding:3px 11px; margin:0 6px 7px 0}
.post {white-space:pre-wrap; overflow-wrap:anywhere; max-height:360px; overflow:auto}
mark {background:#ffe066; color:#14213d; border-radius:3px}
.note {text-align:center; color:#5b6784; font-size:.85rem}
</style>""")

st.html("<div class='hero'><h1>Fake Job Post Detector</h1>"
        "<p>Check a job ad before you share your details.</p></div>")

col1, col2, col3 = st.columns(3)
col1.button("Try real example", on_click=set_text, args=(examples["real"],))
col2.button("Try fake example", on_click=set_text, args=(examples["fake"],))
col3.button("Clear", on_click=set_text, args=("",))

text = st.text_area("Paste the job post here", key="job_text", height=260, max_chars=50000,
                    placeholder="Title, company details, description, requirements, benefits")
st.button("Check job post", type="primary")

if text.strip():
    if vectorizer.transform([text]).nnz == 0:
        st.html("<div class='card'>Not enough known words to judge this text.</div>")
    else:
        score = round(model.predict_proba([text])[0][1] * 100)
        if score < 35:
            label, color, advice = "Low risk", "#1a8a5a", "No strong warning signs in the wording. Still verify the employer."
        elif score < 65:
            label, color, advice = "Medium risk", "#b86e00", "Some warning signs. Check the company before applying."
        else:
            label, color, advice = "High risk", "#d12f45", "Strong scam-like wording. Do not send money or ID documents."
        short = "<p>The text is very short, so the score may be wrong.</p>" if len(text.split()) < 30 else ""
        st.html(f"<div class='card result'>"
                f"<div class='ring' style='background:conic-gradient({color} {score}%,#e8ebf4 0)'>"
                f"<div style='color:{color}'>{score}<small>out of 100</small></div></div>"
                f"<div class='info'><b style='color:{color}'>{label}</b><p>{advice}</p>{short}</div></div>")

        words = suspicious_words(text)
        if words:
            chips = "".join(f"<span class='chip'>{html.escape(w)}</span>" for w in words)
            st.html(f"<div class='card'><h3>Words that raised the score</h3>{chips}</div>")
            st.html(f"<div class='card'><h3>Highlighted post</h3><div class='post'>{highlight(text, words)}</div></div>")

st.html("<p class='note'>This result is an estimate, not proof. Never pay money to apply for a job.</p>")
