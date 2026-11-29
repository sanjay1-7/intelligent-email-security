
import json
import pickle
import time

import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from email_preprocessor import clean_email_text


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "Dataset" / "email_dataset.csv"

MODEL_PATH = BASE / "model.pkl"
VECTORIZER_PATH = BASE / "trasformer.pkl"
RESULT_PATH = BASE / "model_evaluation.json"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n==========================================")
print(" INTELLIGENT EMAIL SECURITY SYSTEM")
print(" CONSISTENT TEXT PREPROCESSING")
print("==========================================")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found: " + str(DATA_PATH)
    )

df = pd.read_csv(DATA_PATH)

if not {"email", "label"}.issubset(df.columns):
    raise ValueError(
        "Dataset must contain email and label columns."
    )

df = df.dropna(subset=["email", "label"]).copy()

df["label"] = (
    df["label"]
    .astype(str)
    .str.lower()
    .str.strip()
)

df = df[df["label"].isin(["ham", "spam"])].copy()

df["email"] = df["email"].apply(clean_email_text)

df = df[df["email"].str.len() > 0].copy()

print("\nDataset loaded successfully!")
print("Records before duplicate removal:", len(df))


# ==========================================
# 3. REMOVE EXACT DUPLICATES
# ==========================================

before = len(df)

df = df.drop_duplicates(
    subset=["email"],
    keep="first"
).copy()

removed = before - len(df)

print("Duplicate records removed:", removed)
print("Records after duplicate removal:", len(df))

print("\nClass distribution:")
print(df["label"].value_counts())

if df["label"].nunique() != 2:
    raise ValueError(
        "Both ham and spam classes are required."
    )


# ==========================================
# 4. SPLIT DATASET
# ==========================================

X = df["email"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. TF-IDF FEATURE EXTRACTION
# ==========================================

print("\nBuilding TF-IDF features...")

vectorizer = FeatureUnion([
    (
        "word_tfidf",
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            max_features=15000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2
        )
    ),
    (
        "character_tfidf",
        TfidfVectorizer(
            analyzer="char",
            lowercase=True,
            max_features=10000,
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2
        )
    )
])

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("TF-IDF extraction completed!")
print("Training feature shape:", X_train_vec.shape)
print("Testing feature shape:", X_test_vec.shape)


# ==========================================
# 6. DEFINE ML ALGORITHMS
# ==========================================

models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    ),

    "Logistic Regression Balanced": LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Support Vector Machine": SVC(
        kernel="linear",
        C=1.0,
        class_weight=None,
        probability=True,
        random_state=42
    )
}


# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

results = {}
trained_models = {}

for name, model in models.items():

    print("\n==========================================")
    print("Training:", name)
    print("==========================================")

    start_time = time.time()

    model.fit(X_train_vec, y_train)

    training_time = time.time() - start_time

    predictions = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["ham", "spam"]
    )

    true_ham = int(matrix[0][0])
    false_spam = int(matrix[0][1])

    false_positive_rate = (
        false_spam / (true_ham + false_spam)
        if (true_ham + false_spam) > 0
        else 0
    )

    results[name] = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(
            float(false_positive_rate), 4
        ),
        "training_time": round(float(training_time), 4),
        "confusion_matrix": matrix.tolist()
    }

    trained_models[name] = model

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Spam Precision:", round(precision * 100, 2), "%")
    print("Spam Recall:", round(recall * 100, 2), "%")
    print("Spam F1-score:", round(f1, 4))

    print(
        "False Positive Rate:",
        round(false_positive_rate * 100, 2),
        "%"
    )

    print("Training Time:", round(training_time, 2), "seconds")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=["ham", "spam"],
            zero_division=0
        )
    )


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

print("\n==========================================")
print("FINAL MODEL COMPARISON")
print("==========================================")

comparison = pd.DataFrame(results).T

print(comparison)

best_name = max(
    results,
    key=lambda name: (
        results[name]["f1_score"],
        -results[name]["false_positive_rate"],
        results[name]["precision"],
        results[name]["accuracy"]
    )
)

best_model = trained_models[best_name]

print("\nSelected Model:", best_name)


# ==========================================
# 9. SAVE MODEL AND VECTORIZER
# ==========================================

with open(MODEL_PATH, "wb") as file:
    pickle.dump(best_model, file)

with open(VECTORIZER_PATH, "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel and vectorizer saved!")


# ==========================================
# 10. SAVE EVALUATION RESULTS
# ==========================================

evaluation_data = {
    "dataset_size": int(len(df)),
    "duplicates_removed": int(removed),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "selected_model": best_name,
    "models": results
}

with open(RESULT_PATH, "w", encoding="utf-8") as file:
    json.dump(
        evaluation_data,
        file,
        indent=4
    )


# ==========================================
# 11. COMPLETION
# ==========================================

print("\n==========================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("==========================================")

print("Dataset size:", len(df))
print("Duplicates removed:", removed)
print("Selected model:", best_name)

print("Model:", MODEL_PATH.name)
print("Vectorizer:", VECTORIZER_PATH.name)
print("Evaluation:", RESULT_PATH.name)

print("\nAll algorithms evaluated successfully!")
