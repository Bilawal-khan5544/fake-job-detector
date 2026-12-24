# Fake Job Post Detector

Checks a job post and gives a risk score (Low / Medium / High), with the words
that raised the score. Built with Python, scikit-learn and Streamlit.

The result is an estimate, not proof.

## How it works

The title, company profile, description, requirements and benefits are joined,
turned into TF-IDF features and passed to Logistic Regression with balanced
class weights.

## Run

    pip install -r requirements.txt
    streamlit run streamlit_app.py

To retrain, put `fake_job_postings.csv` in this folder and run `python train.py`.

## Results on the test set (fake class)

| Precision | Recall | F1 |
|---|---|---|
| 0.747 | 0.825 | 0.784 |

## Limitations

The data is in English and from 2012-2014, so newer types of scams may be missed.
