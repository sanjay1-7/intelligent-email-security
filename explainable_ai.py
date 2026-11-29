
import numpy as np


def explain_prediction(model, vectorizer, email_text, top_n=8):

    if not hasattr(model, "coef_"):
        return {
            "supported": False,
            "spam_words": [],
            "ham_words": [],
            "message": "This model does not support coefficient-based explanations."
        }

    classes = [str(value).lower() for value in model.classes_]

    if "spam" not in classes or "ham" not in classes:
        return {
            "supported": False,
            "spam_words": [],
            "ham_words": [],
            "message": "Could not identify HAM and SPAM classes."
        }

    if len(classes) != 2:
        return {
            "supported": False,
            "spam_words": [],
            "ham_words": [],
            "message": "Explanation supports binary classification only."
        }

    # Convert model coefficients safely, including sparse coefficients.
    raw_coefficients = model.coef_

    if hasattr(raw_coefficients, "toarray"):
        raw_coefficients = raw_coefficients.toarray()

    coefficients = np.asarray(
        raw_coefficients, dtype=float
    ).ravel()

    # Binary SVM decision scores favour classes_[1].
    if classes[1] != "spam":
        coefficients = -coefficients

    # Transform the email using the trained TF-IDF vectorizer.
    transformed = vectorizer.transform([email_text])

    if transformed.nnz == 0:
        return {
            "supported": True,
            "spam_words": [],
            "ham_words": [],
            "message": "No recognized text features were found."
        }

    feature_names = vectorizer.get_feature_names_out()

    # Convert the transformed email to a normal NumPy array.
    feature_values = np.asarray(
        transformed.toarray(), dtype=float
    ).ravel()

    if len(feature_values) != len(coefficients):
        return {
            "supported": False,
            "spam_words": [],
            "ham_words": [],
            "message": "Feature count does not match model coefficients."
        }

    # Calculate feature contributions.
    contributions = feature_values * coefficients

    spam_features = []
    ham_features = []

    for index, value in enumerate(feature_values):

        if value == 0:
            continue

        feature_name = feature_names[index]

        # Show readable word-level features.
        if not feature_name.startswith("word_tfidf__"):
            continue

        display_name = feature_name.replace(
            "word_tfidf__", "", 1
        )

        contribution = float(contributions[index])

        if contribution > 0:
            spam_features.append(
                (display_name, contribution)
            )

        elif contribution < 0:
            ham_features.append(
                (display_name, abs(contribution))
            )

    spam_features.sort(
        key=lambda item: item[1],
        reverse=True
    )

    ham_features.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return {
        "supported": True,
        "spam_words": spam_features[:top_n],
        "ham_words": ham_features[:top_n],
        "message": "Explanation generated successfully."
    }
