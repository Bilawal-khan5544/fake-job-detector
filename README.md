# Fake Job Post Detector

FastAPI + TF-IDF + Logistic Regression. The result is an estimate, not proof.

## Run locally (Python 3.12)

    pip install -r requirements.txt
    python train.py                  # needs fake_job_postings.csv here
    uvicorn main:app --reload        # open http://127.0.0.1:8000

`model.joblib` and `examples.json` are included, so you can skip training.
Retrain if you change library versions.

## Results (held-out 20%, duplicates removed, fake class)

| Precision | Recall | F1 |
|---|---|---|
| 0.747 | 0.825 | 0.784 |

About 1 in 4 flagged posts is actually real, and about 1 in 6 fakes is missed.

## API

`POST /predict` with `{"text": "..."}` returns `score` (0-100), `label`
(Low below 35, Medium 35-64, High 65+), `words`, `spans` (for highlighting)
and `word_count`. `score` is null if the model knows none of the words.

## Deploy on Render

1. Push this folder to a GitHub repository, including `model.joblib` and `examples.json`.
2. In Render choose **New > Web Service** and connect the repository.
3. Set Runtime to **Python 3**, then:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Pick an instance type and create the service. `.python-version` selects Python.
5. Open the service URL and try both example buttons.

Free instances sleep when idle, so open the site a few minutes before a demo.

## Limits

- Trained on English posts from the EMSCAD dataset (2012-2014); newer scams may be missed.
- Scores are model output, not calibrated probabilities.
- Highlighted words are statistical associations, not evidence of fraud.
- It reads only the text, not the employer, links or salary claims' truth.

