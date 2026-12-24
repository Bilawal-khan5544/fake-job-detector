import html

import streamlit as st

from main import Post, examples, predict  # same model and logic as the FastAPI app

st.set_page_config(page_title="Fake Job Post Detector")
st.title("Fake Job Post Detector")
st.caption("This is an estimate, not proof. A low score does not make a job safe. Never pay to apply.")


def fill(value):
    st.session_state.post = value


real, fake, clear = st.columns(3)
real.button("Try real example", on_click=fill, args=(examples["real"],))
fake.button("Try fake example", on_click=fill, args=(examples["fake"],))
clear.button("Clear", on_click=fill, args=("",))

text = st.text_area("Job post (press Ctrl+Enter or click outside to analyze)",
                    key="post", height=300, max_chars=50_000)

if text.strip():
    result = predict(Post(text=text))
    if result["score"] is None:
        st.info("No words the model recognizes yet.")
    else:
        show = {"Low": st.success, "Medium": st.warning, "High": st.error}[result["label"]]
        show(f"{result['label']} risk: {result['score']}/100")
        st.progress(result["score"])
        if result["word_count"] < 30:
            st.info("Very short text, so this score is unreliable.")
        if result["words"]:
            st.subheader("Words that raised the score")
            st.write(", ".join(result["words"]))
            parts, pos = [], 0
            for start, end in result["spans"]:
                parts.append(html.escape(text[pos:start]))
                parts.append(f"<mark>{html.escape(text[start:end])}</mark>")
                pos = end
            parts.append(html.escape(text[pos:]))
            st.html(f"<div style='white-space:pre-wrap'>{''.join(parts)}</div>")
