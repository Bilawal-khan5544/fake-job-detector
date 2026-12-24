"""Train the detector: python train.py [path/to/fake_job_postings.csv]"""
import json
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "fake_job_postings.csv")
df["text"] = df[FIELDS].fillna("").agg("\n\n".join, axis=1).str.strip()
# Drop empty and duplicate posts so copies can't sit in both train and test
df = df[df.text != ""].drop_duplicates("text")

X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.fraudulent, test_size=0.2, stratify=df.fraudulent, random_state=42)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
])
model.fit(X_train, y_train)

print(f"Rows used: {len(df)}  (train {len(X_train)}, test {len(X_test)}, fake in test {y_test.sum()})")
print(classification_report(y_test, model.predict(X_test), target_names=["real", "fake"], digits=3))
joblib.dump(model, "model.joblib", compress=3)

# Demo buttons use posts the model never trained on, picked without looking at its scores
examples = {}
for name, label in (("real", 0), ("fake", 1)):
    pool = X_test[(y_test == label) & X_test.str.len().between(800, 3000)]
    examples[name] = pool.sample(1, random_state=7).iloc[0]
with open("examples.json", "w", encoding="utf-8") as f:
    json.dump(examples, f, ensure_ascii=False)
print("Saved model.joblib and examples.json")
