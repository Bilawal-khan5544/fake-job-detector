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


st.title("Fake Job Post Detector")
st.write("Paste a job post in English to check it for scam-like wording.")
st.caption("This is only an estimate, not proof. Never pay money to apply for a job.")

col1, col2, col3 = st.columns(3)
col1.button("Try real example", on_click=set_text, args=(examples["real"],))
col2.button("Try fake example", on_click=set_text, args=(examples["fake"],))
col3.button("Clear", on_click=set_text, args=("",))

text = st.text_area("Job post (press Ctrl+Enter to check)", key="job_text", height=300, max_chars=50000)

if text.strip():
    if vectorizer.transform([text]).nnz == 0:
        st.info("Not enough known words to judge this text.")
    else:
        score = round(model.predict_proba([text])[0][1] * 100)

        if score < 35:
            st.success(f"Low risk: {score}/100")
        elif score < 65:
            st.warning(f"Medium risk: {score}/100")
        else:
            st.error(f"High risk: {score}/100")
        st.progress(score)

        if len(text.split()) < 30:
            st.info("The text is very short, so the score may be wrong.")

        words = suspicious_words(text)
        if words:
            st.subheader("Words that raised the score")
            st.write(", ".join(words))
            st.html(f"<div style='white-space: pre-wrap'>{highlight(text, words)}</div>")
