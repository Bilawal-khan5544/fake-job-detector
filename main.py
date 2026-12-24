import base64
import html
import json
import os
import re

import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Fake Job Post Detector", layout="wide")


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
.stApp {background:radial-gradient(circle at 15% 0,#dfe4ff,transparent 40%),#f4f6fc; color:#111b3d}
header[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1180px; padding-top:3.5rem}
.hero {background:linear-gradient(120deg,#0f1747,#2c3aa0 60%,#6a4bd8); color:#fff; border-radius:24px; padding:32px 36px; box-shadow:0 18px 40px #1f2a6d40}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.9rem,5vw,3rem)}
.hero p {margin:6px 0 16px; font-size:1.1rem; opacity:.9}
.hero span {display:inline-block; border:1px solid #ffffff55; background:#ffffff1a; border-radius:999px; padding:5px 14px; margin:0 8px 8px 0; font-size:.85rem}
.stApp textarea {background:#fff; color:#111b3d; caret-color:#111b3d; font-size:1rem}
.stApp label p {color:#111b3d; font-weight:700}
.stButton button {min-height:48px; border-radius:12px; font-weight:600; background:#fff; color:#2c3aa0; border:1px solid #c9d0f0}
.stButton button:hover {border-color:#2c3aa0; background:#eef0ff; color:#2c3aa0}
.stButton button[kind="primary"] {background:linear-gradient(90deg,#2c3aa0,#6a4bd8); color:#fff; border:0; box-shadow:0 8px 20px #4b3fc04d}
.card {background:#fff; color:#111b3d; border:1px solid #e1e5f5; border-radius:20px; padding:22px; box-shadow:0 10px 30px #1f2a6d14}
.card h3 {color:#111b3d; font-size:1.05rem; margin:0 0 12px; padding:0}
.center {text-align:center}
.ring {width:190px; height:190px; border-radius:50%; display:grid; place-items:center; margin:4px auto 12px}
.ring div {width:152px; height:152px; border-radius:50%; background:#fff; display:grid; place-content:center; font-size:3.2rem; font-weight:800; line-height:1}
.ring small {display:block; font-size:.8rem; font-weight:400; color:#5b6784}
.pill {display:inline-block; color:#fff; border-radius:999px; padding:6px 20px; font-weight:700; font-size:1.1rem}
.chip {display:inline-block; background:#ffe066; color:#111b3d; border-radius:999px; padding:4px 12px; margin:0 6px 8px 0}
.post {white-space:pre-wrap; overflow-wrap:anywhere; max-height:380px; overflow:auto}
mark {background:#ffe066; color:#111b3d; border-radius:3px}
.tips {display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:16px; margin-top:8px}
.tips b {display:block; margin-bottom:4px}
.hero {display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:24px}
.intro {flex:1; min-width:260px}
.me {text-align:center; margin:auto}
.me img {width:150px; height:150px; border-radius:50%; object-fit:cover; object-position:center top; border:4px solid #fff; box-shadow:0 10px 24px #0004; margin-bottom:8px}
.me b, .me small {display:block}
.me b {font-size:1.15rem}
.me small {opacity:.85}
.note {text-align:center; color:#5b6784; font-size:.85rem}
</style>""")

# the photo is profile.jpg in the same folder
photo = ""
if os.path.exists("profile.jpg"):
    with open("profile.jpg", "rb") as f:
        data = base64.b64encode(f.read()).decode()
    photo = f"<img src='data:image/jpeg;base64,{data}' alt='Bilawal Khan'>"

st.html("<div class='hero'><div class='intro'><h1>Fake Job Post Detector</h1>"
        "<p>Check a job ad before you share your details or apply.</p>"
        "<span>Learned from 12,800 job ads</span><span>Caught 82% of fakes in testing</span>"
        "<span>Shows the words behind the score</span></div>"
        f"<div class='me'>{photo}<small>Created by</small><b>Bilawal Khan</b>"
        "<small>Junior Data Scientist</small></div></div>")

left, right = st.columns([1.7, 1], gap="large")

with left:
    col1, col2, col3 = st.columns(3)
    col1.button("Try real example", on_click=set_text, args=(examples["real"],), width="stretch")
    col2.button("Try fake example", on_click=set_text, args=(examples["fake"],), width="stretch")
    col3.button("Clear", on_click=set_text, args=("",), width="stretch")
    text = st.text_area("Paste the job post here", key="job_text", height=330, max_chars=50000,
                        placeholder="Title, company details, description, requirements, benefits")
    st.button("Check job post", type="primary", width="stretch")

score, words = None, []
if text.strip() and vectorizer.transform([text]).nnz > 0:
    score = round(model.predict_proba([text])[0][1] * 100)
    words = suspicious_words(text)

if score is None:
    number, label, color = "–", "Waiting for a job post", "#8a93b2"
    advice = "Paste a post or try an example."
    if text.strip():
        advice = "Not enough known words to judge this text."
elif score < 35:
    number, label, color = score, "Low risk", "#14855a"
    advice = "No strong warning signs in the wording. Still verify the employer."
elif score < 65:
    number, label, color = score, "Medium risk", "#b56a00"
    advice = "Some warning signs. Check the company before applying."
else:
    number, label, color = score, "High risk", "#d12f45"
    advice = "Strong scam-like wording. Do not send money or ID documents."

if score is not None and len(text.split()) < 30:
    advice += " The text is very short, so this score may be wrong."

with right:
    st.html(f"<div class='card center'><div class='ring' style='background:conic-gradient({color} {score or 0}%,#e9ecf8 0)'>"
            f"<div style='color:{color}'>{number}<small>out of 100</small></div></div>"
            f"<span class='pill' style='background:{color}'>{label}</span><p>{advice}</p></div>")
    if words:
        chips = "".join(f"<span class='chip'>{html.escape(w)}</span>" for w in words)
        st.html(f"<div class='card'><h3>Words that raised the score</h3>{chips}</div>")

if words:
    st.html(f"<div class='card'><h3>Highlighted post</h3><div class='post'>{highlight(text, words)}</div></div>")

st.html("<div class='tips'>"
        "<div class='card'><b>Never pay to apply</b>Fees for training, equipment or processing are a warning sign.</div>"
        "<div class='card'><b>Check the company</b>Find the same opening on the employer’s own website.</div>"
        "<div class='card'><b>Protect your documents</b>Don’t send ID or bank details before a real interview.</div>"
        "</div>")
st.html("<p class='note'>This result is an estimate, not proof.</p>")
