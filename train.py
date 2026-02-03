import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

# 1) Load dataset
DATA_PATH = "data/spam.csv"
df = pd.read_csv(DATA_PATH)

print("✅ Loaded:", DATA_PATH)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())

# 2) Standardize column names
df.columns = [c.strip().lower() for c in df.columns]

# 3) Basic cleaning
df = df.dropna()
df = df.drop_duplicates()

print("\n✅ After dropna + drop_duplicates")
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# ----------------------------
# Step 2: Validate schema/labels + create X/y + split
# ----------------------------

# Confirm required columns exist
required_cols = {"sms", "label"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

# Ensure label is numeric 0/1
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])

unique_labels = sorted(df["label"].unique().tolist())
print("\nUnique labels:", unique_labels)

if unique_labels != [0, 1]:
    raise ValueError(f"Expected labels [0, 1], but got {unique_labels}")

# X = text, y = label
X = df["sms"].astype(str)
y = df["label"].astype(int)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n✅ Split done")
print("Train size:", len(X_train))
print("Test size:", len(X_test))
print("Spam ratio (train):", y_train.mean())
print("Spam ratio (test):", y_test.mean())

# (Optional) very light manual normalization (safe)
X_train_clean = X_train.str.lower().str.strip()
X_test_clean = X_test.str.lower().str.strip()

# Pipeline: text -> numbers -> model
pipeline = Pipeline([
    ("vectorizer", CountVectorizer()),      # tokenization + vocab + counts
    ("model", MultinomialNB())              # classic spam classifier
])

# Train
pipeline.fit(X_train_clean, y_train)

# Predict
y_pred = pipeline.predict(X_test_clean)

# Evaluate
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n✅ Model trained")
print("Accuracy:", round(acc, 4))
print("\nConfusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/spam_pipeline.pkl")
print("\n✅ Saved: model/spam_pipeline.pkl")