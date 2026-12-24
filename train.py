import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_csv("fake_job_postings.csv")

# join the text columns into one, empty values become ""
cols = ["title", "company_profile", "description", "requirements", "benefits"]
df["text"] = df[cols].fillna("").agg("\n\n".join, axis=1).str.strip()

# same ad appears many times, remove copies before splitting
df = df[df["text"] != ""].drop_duplicates("text")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["fraudulent"], test_size=0.2, stratify=df["fraudulent"], random_state=42
)

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True),
    LogisticRegression(class_weight="balanced", max_iter=2000),
)
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test), target_names=["real", "fake"], digits=3))
joblib.dump(model, "model.joblib", compress=3)

# one real and one fake ad from the test set for the demo buttons
examples = {}
for name, label in [("real", 0), ("fake", 1)]:
    ads = X_test[(y_test == label) & X_test.str.len().between(800, 3000)]
    examples[name] = ads.sample(1, random_state=7).iloc[0]

with open("examples.json", "w", encoding="utf-8") as f:
    json.dump(examples, f)
