
import json
import pickle
from pathlib import Path
from datetime import datetime
from email import policy
from email.parser import BytesParser

import pandas as pd
import streamlit as st

from email_preprocessor import prepare_email
from phishing_detector import analyze_phishing
from explainable_ai import explain_prediction


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "trasformer.pkl"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
EVALUATION_PATH = BASE_DIR / "model_evaluation.json"

st.set_page_config(
    page_title="Intelligent Email Security System",
    page_icon="📧",
    layout="wide"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model_files():
    with open(MODEL_PATH, "rb") as file:
        loaded_model = pickle.load(file)

    with open(VECTORIZER_PATH, "rb") as file:
        loaded_vectorizer = pickle.load(file)

    return loaded_model, loaded_vectorizer


try:
    model, vectorizer = load_model_files()
    model_error = None
except Exception as error:
    model = None
    vectorizer = None
    model_error = str(error)


# ==========================================
# 3. LOAD EVALUATION RESULTS
# ==========================================

def load_evaluation():
    if not EVALUATION_PATH.exists():
        return None

    try:
        with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


# ==========================================
# 4. EMAIL FILE (.EML) READER
# ==========================================

def extract_eml_content(uploaded_file):
    """
    Read an .eml file using Python's standard email parser.
    Returns sender, subject and readable message body.
    """
    message = BytesParser(policy=policy.default).parsebytes(
        uploaded_file.getvalue()
    )

    sender = str(message.get("From", "Not available"))
    subject = str(message.get("Subject", ""))

    plain_parts = []
    html_parts = []

    for part in message.walk():
        if part.is_multipart():
            continue

        # Ignore attached files; only inspect the email body.
        if part.get_content_disposition() == "attachment":
            continue

        content_type = part.get_content_type().lower()

        if content_type not in ("text/plain", "text/html"):
            continue

        try:
            content = part.get_content()
        except (LookupError, UnicodeDecodeError, AttributeError):
            try:
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                content = payload.decode(charset, errors="replace")
            except Exception:
                continue

        if not isinstance(content, str):
            continue

        if content_type == "text/plain":
            plain_parts.append(content)
        elif content_type == "text/html":
            html_parts.append(content)

    # Prefer plain text. Use HTML only if no plain-text body exists.
    if plain_parts:
        body = "\n\n".join(plain_parts).strip()
    elif html_parts:
        body = "\n\n".join(html_parts).strip()
    else:
        body = ""

    if not subject.strip() and not body.strip():
        raise ValueError(
            "The uploaded .eml file does not contain a readable subject or body."
        )

    return sender, subject, body


# ==========================================
# 5. PREDICTION HISTORY
# ==========================================

HISTORY_COLUMNS = [
    "Timestamp",
    "Subject",
    "Prediction",
    "Spam Probability (%)",
    "Phishing Risk Score",
    "Phishing Risk Level"
]


def load_history():
    if HISTORY_PATH.exists():
        try:
            history = pd.read_csv(HISTORY_PATH)

            for column in HISTORY_COLUMNS:
                if column not in history.columns:
                    history[column] = None

            return history[HISTORY_COLUMNS]

        except (OSError, pd.errors.EmptyDataError):
            pass

    return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(record):
    history = load_history()
    new_record = pd.DataFrame([record])
    history = pd.concat([history, new_record], ignore_index=True)
    history.to_csv(HISTORY_PATH, index=False)


# ==========================================
# 6. EMAIL CLASSIFICATION
# ==========================================

def predict_email(subject, body):
    # Use exactly the same preprocessing used during model training.
    email_text = prepare_email(subject, body)

    if not email_text:
        raise ValueError("Email contains no usable text.")

    transformed_email = vectorizer.transform([email_text])

    prediction = str(
        model.predict(transformed_email)[0]
    ).lower()

    spam_probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed_email)[0]
        classes = [str(value).lower() for value in model.classes_]

        if "spam" in classes:
            spam_probability = float(
                probabilities[classes.index("spam")]
            )

    return email_text, prediction, spam_probability


# ==========================================
# 7. INDIVIDUAL ANALYSIS REPORT
# ==========================================

def build_analysis_report(report_data):
    """
    Build a plain-text report for one analysed email.
    The email body itself is not included in the report.
    """
    lines = [
        "INTELLIGENT EMAIL SECURITY AND SPAM DETECTION SYSTEM",
        "INDIVIDUAL EMAIL ANALYSIS REPORT",
        "=" * 62,
        "",
        f"Analysis Date and Time: {report_data['timestamp']}",
        f"Sender: {report_data['sender']}",
        f"Email Subject: {report_data['subject']}",
        "",
        "1. EMAIL CLASSIFICATION",
        "-" * 62,
        f"Prediction: {report_data['prediction'].upper()}",
    ]

    spam_probability = report_data["spam_probability"]
    if spam_probability is not None:
        lines.append(
            f"Estimated Spam Probability: {spam_probability * 100:.2f}%"
        )
    else:
        lines.append("Estimated Spam Probability: Not available")

    lines.extend([
        "",
        "2. PHISHING RISK ANALYSIS",
        "-" * 62,
        f"Phishing Risk Score: {report_data['risk_score']}/100",
        f"Phishing Risk Level: {report_data['risk_level']}",
        "",
        "Detected URLs:"
    ])

    urls = report_data["urls"]
    if urls:
        lines.extend([f"- {url}" for url in urls])
    else:
        lines.append("No URLs found.")

    lines.extend(["", "Risk Indicators:"])
    indicators = report_data["indicators"]
    if indicators:
        lines.extend([f"- {item}" for item in indicators])
    else:
        lines.append("No suspicious indicators detected.")

    lines.extend([
        "",
        "3. EXPLAINABLE AI (XAI)",
        "-" * 62,
        "Features supporting SPAM:"
    ])

    spam_words = report_data["spam_words"]
    if spam_words:
        lines.extend([
            f"- {word}: {contribution:.4f}"
            for word, contribution in spam_words
        ])
    else:
        lines.append("No active SPAM-supporting word features found.")

    lines.extend(["", "Features supporting HAM:"])
    ham_words = report_data["ham_words"]
    if ham_words:
        lines.extend([
            f"- {word}: {contribution:.4f}"
            for word, contribution in ham_words
        ])
    else:
        lines.append("No active HAM-supporting word features found.")

    if report_data["xai_message"]:
        lines.extend(["", "XAI Message:", report_data["xai_message"]])

    lines.extend([
        "",
        "4. IMPORTANT LIMITATIONS",
        "-" * 62,
        "Spam probability is a model estimate, not a guarantee.",
        "XAI feature contributions are not proof of causation.",
        "Character-level features also influence the ML prediction.",
        "Phishing analysis is rule-based and does not check live website",
        "reputation, redirects, domain age, or real-time threat feeds.",
        "A LOW phishing score does not guarantee that an email is safe.",
        "",
        "=" * 62,
        "Generated by the MCA Email Security Project"
    ])

    return "\n".join(lines)


# ==========================================
# 8. APPLICATION HEADER AND MODEL CHECK
# ==========================================

st.title("📧 Intelligent Email Security and Spam Detection System")
st.write(
    "Machine Learning-based email classification with "
    "phishing-risk analysis and Explainable AI."
)
st.divider()

if model_error:
    st.error("Model loading failed: " + model_error)
    st.info(
        "Check that model.pkl and trasformer.pkl are present "
        "in your project folder."
    )
    st.stop()


# ==========================================
# 9. APPLICATION TABS
# ==========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📩 Email Detection",
    "📜 Prediction History",
    "📊 Model Dashboard",
    "📈 Security Analytics"
])


# ==========================================
# TAB 1 - EMAIL DETECTION
# ==========================================

with tab1:
    st.header("Email Spam and Phishing Detection")
    st.write(
        "Type an email manually or upload an .eml email file "
        "to analyse its contents."
    )

    # Upload and parse an actual email file.
    st.subheader("Upload Email File")
    uploaded_eml = st.file_uploader(
        "Choose an email file",
        type=["eml"],
        help="Upload a saved email in .eml format.",
        key="email_eml_uploader"
    )

    if st.button(
        "📂 Load Email File",
        disabled=(uploaded_eml is None),
        key="load_email_file_button"
    ):
        try:
            sender_value, subject_value, body_value = extract_eml_content(
                uploaded_eml
            )

            # Set widget state before the subject/body widgets are created.
            st.session_state["email_subject_input"] = subject_value
            st.session_state["email_body_input"] = body_value
            st.session_state["email_sender_input"] = sender_value
            st.session_state["eml_loaded_notice"] = True
            st.session_state["eml_error_notice"] = None

        except Exception as error:
            st.session_state["eml_loaded_notice"] = False
            st.session_state["eml_error_notice"] = str(error)

    if st.session_state.get("eml_error_notice"):
        st.error(
            "Could not read the uploaded email: "
            + st.session_state["eml_error_notice"]
        )

    if st.session_state.get("eml_loaded_notice"):
        st.success("Email file loaded. Review the extracted content below.")
        st.caption(
            "Sender: "
            + st.session_state.get("email_sender_input", "Not available")
        )

    st.divider()
    st.subheader("Email Content")

    subject = st.text_input(
        "Email Subject",
        placeholder="Enter email subject",
        key="email_subject_input"
    )

    body = st.text_area(
        "Email Message",
        height=220,
        placeholder="Paste the complete email message or load an .eml file",
        key="email_body_input"
    )

    if st.button("🔍 Analyse Email", type="primary"):
        if not subject.strip() and not body.strip():
            st.warning("Please enter an email subject/message or upload an .eml file.")
        else:
            try:
                # EMAIL CLASSIFICATION
                email_text, prediction, spam_probability = predict_email(
                    subject, body
                )

                # PHISHING ANALYSIS
                phishing_result = analyze_phishing(subject, body)
                risk_score = phishing_result["score"]
                risk_level = phishing_result["risk_level"]

                st.divider()
                st.subheader("1. Email Classification")

                if prediction == "spam":
                    st.error("🚨 SPAM EMAIL DETECTED")
                elif prediction == "ham":
                    st.success("✅ HAM EMAIL DETECTED")
                else:
                    st.warning("Prediction: " + prediction.upper())

                if spam_probability is not None:
                    st.metric(
                        "Spam Probability",
                        f"{spam_probability * 100:.2f}%"
                    )
                    st.progress(max(0.0, min(1.0, spam_probability)))
                    st.caption(
                        "This is the model's estimated probability, "
                        "not a guarantee of the email's true status."
                    )

                # PHISHING RISK
                st.divider()
                st.subheader("2. Phishing Risk Analysis")

                st.metric("Phishing Risk Score", f"{risk_score}/100")

                if risk_level == "HIGH":
                    st.error("🚨 HIGH PHISHING RISK")
                elif risk_level == "MEDIUM":
                    st.warning("⚠️ MEDIUM PHISHING RISK")
                else:
                    st.success("✅ LOW PHISHING RISK")

                st.write("**Detected URLs:**")
                if phishing_result["urls"]:
                    for url in phishing_result["urls"]:
                        st.write("- " + url)
                else:
                    st.write("No URLs found.")

                st.write("**Risk Indicators:**")
                if phishing_result["indicators"]:
                    for indicator in phishing_result["indicators"]:
                        st.write("- " + indicator)
                else:
                    st.write("No suspicious indicators detected.")

                # ==========================================
                # EXPLAINABLE AI - CONTRIBUTIONS AS PERCENTAGES
                # ==========================================

                st.divider()
                st.subheader("3. Explainable AI (XAI)")

                explanation = explain_prediction(
                    model,
                    vectorizer,
                    email_text,
                    top_n=8
                )

                spam_words = []
                ham_words = []
                xai_message = explanation.get("message", "")

                if explanation["supported"]:
                    st.write(
                        "The following active word and phrase features "
                        "contributed to the model's decision."
                    )

                    spam_words = explanation["spam_words"]
                    ham_words = explanation["ham_words"]

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Words supporting SPAM**")

                        if spam_words:
                            spam_df = pd.DataFrame(
                                spam_words,
                                columns=[
                                    "Word / Phrase",
                                    "Contribution (%)"
                                ]
                            )

                            spam_df["Contribution (%)"] = spam_df[
                                "Contribution (%)"
                            ].map(
                                lambda value: f"{float(value) * 100:.2f}%"
                            )

                            st.dataframe(
                                spam_df,
                                width="stretch",
                                hide_index=True
                            )
                        else:
                            st.info(
                                "No active word features supporting SPAM were found."
                            )

                    with col2:
                        st.markdown("**Words supporting HAM**")

                        if ham_words:
                            ham_df = pd.DataFrame(
                                ham_words,
                                columns=[
                                    "Word / Phrase",
                                    "Contribution (%)"
                                ]
                            )

                            ham_df["Contribution (%)"] = ham_df[
                                "Contribution (%)"
                            ].map(
                                lambda value: f"{float(value) * 100:.2f}%"
                            )

                            st.dataframe(
                                ham_df,
                                width="stretch",
                                hide_index=True
                            )
                        else:
                            st.info(
                                "No active word features supporting HAM were found."
                            )

                    st.caption(explanation["message"])
                    st.caption(
                        "These are model feature contributions, not proof "
                        "that an individual word caused the classification. "
                        "Character-level features also affect the prediction."
                    )
                else:
                    st.warning(explanation["message"])

                # SAVE HISTORY AND PREPARE INDIVIDUAL REPORT
                analysis_timestamp = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                record = {
                    "Timestamp": analysis_timestamp,
                    "Subject": subject,
                    "Prediction": prediction.upper(),
                    "Spam Probability (%)": (
                        round(spam_probability * 100, 2)
                        if spam_probability is not None else None
                    ),
                    "Phishing Risk Score": risk_score,
                    "Phishing Risk Level": risk_level
                }

                save_history(record)

                report_data = {
                    "timestamp": analysis_timestamp,
                    "sender": st.session_state.get(
                        "email_sender_input", "Not available"
                    ),
                    "subject": subject if subject.strip() else "(No subject)",
                    "prediction": prediction,
                    "spam_probability": spam_probability,
                    "risk_score": risk_score,
                    "risk_level": risk_level,
                    "urls": phishing_result["urls"],
                    "indicators": phishing_result["indicators"],
                    "spam_words": spam_words,
                    "ham_words": ham_words,
                    "xai_message": xai_message
                }

                st.session_state["last_analysis_report"] = report_data
                st.success("Prediction saved to history.")

                st.caption(
                    "Security note: A LOW phishing score does not guarantee "
                    "that an email is safe. Phishing analysis is rule-based "
                    "and does not check live website reputation."
                )

            except Exception as error:
                st.error("Email analysis failed: " + str(error))

    # Keep the latest report available after Streamlit reruns.
    if st.session_state.get("last_analysis_report"):
        st.divider()
        st.subheader("⬇️ Download Individual Analysis Report")

        report_data = st.session_state["last_analysis_report"]
        report_text = build_analysis_report(report_data)

        st.download_button(
            label="Download Email Analysis Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name="email_security_analysis_report.txt",
            mime="text/plain",
            key="download_individual_analysis_report"
        )

        st.caption(
            "The report includes the prediction, phishing analysis, detected "
            "URLs, risk indicators, XAI features and analysis timestamp. "
            "The original email body is not included."
        )


# ==========================================
# TAB 2 - PREDICTION HISTORY
# ==========================================

with tab2:
    st.header("Email Prediction History")
    history = load_history()

    if not history.empty:
        st.dataframe(
            history,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            label="⬇️ Download Prediction History",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="email_prediction_history.csv",
            mime="text/csv"
        )

        st.divider()
        st.subheader("Prediction Summary")

        col1, col2, col3 = st.columns(3)
        total = len(history)

        spam_count = (
            history["Prediction"].astype(str).str.upper().eq("SPAM").sum()
        )
        ham_count = (
            history["Prediction"].astype(str).str.upper().eq("HAM").sum()
        )

        col1.metric("Total Emails", total)
        col2.metric("Spam Emails", int(spam_count))
        col3.metric("Ham Emails", int(ham_count))
    else:
        st.info("No prediction history available.")


# ==========================================
# TAB 3 - MODEL DASHBOARD
# ==========================================

with tab3:
    st.header("Machine Learning Model Comparison")
    evaluation = load_evaluation()

    if evaluation is None:
        st.warning(
            "model_evaluation.json not found. Run train_and_compare.py first."
        )
    else:
        models = evaluation.get("models", {})
        selected_name = evaluation.get("selected_model")

        if not models:
            st.warning("No model results available.")
        else:
            st.success("Selected Model: " + str(selected_name))

            st.write(
                "Dataset size:",
                evaluation.get("dataset_size", "Not available")
            )
            st.write(
                "Duplicate records removed:",
                evaluation.get("duplicates_removed", "Not available")
            )

            if selected_name in models:
                selected = models[selected_name]

                col1, col2, col3, col4 = st.columns(4)
                col1.metric(
                    "Accuracy",
                    f"{selected.get('accuracy', 0) * 100:.2f}%"
                )
                col2.metric(
                    "Precision",
                    f"{selected.get('precision', 0) * 100:.2f}%"
                )
                col3.metric(
                    "Recall",
                    f"{selected.get('recall', 0) * 100:.2f}%"
                )
                col4.metric(
                    "F1 Score",
                    f"{selected.get('f1_score', 0) * 100:.2f}%"
                )

                st.subheader("Selected Model Confusion Matrix")
                matrix_data = selected.get("confusion_matrix")

                if matrix_data:
                    matrix = pd.DataFrame(
                        matrix_data,
                        index=["Actual Ham", "Actual Spam"],
                        columns=["Predicted Ham", "Predicted Spam"]
                    )
                    st.dataframe(matrix, width="stretch")

            st.divider()
            st.subheader("Algorithm Performance Comparison")

            comparison_data = []
            for name, values in models.items():
                comparison_data.append({
                    "Algorithm": name,
                    "Accuracy (%)": round(
                        values.get("accuracy", 0) * 100, 2
                    ),
                    "Precision (%)": round(
                        values.get("precision", 0) * 100, 2
                    ),
                    "Recall (%)": round(
                        values.get("recall", 0) * 100, 2
                    ),
                    "F1-score (%)": round(
                        values.get("f1_score", 0) * 100, 2
                    ),
                    "False Positive Rate (%)": round(
                        values.get("false_positive_rate", 0) * 100, 2
                    ),
                    "Training Time (sec)": values.get("training_time", 0)
                })

            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(
                comparison_df,
                width="stretch",
                hide_index=True
            )

            st.subheader("Performance Chart")
            chart_data = comparison_df.set_index("Algorithm")[
                [
                    "Accuracy (%)",
                    "Precision (%)",
                    "Recall (%)",
                    "F1-score (%)"
                ]
            ]
            st.bar_chart(chart_data)

            st.caption(
                "Metrics are based on the held-out test split. "
                "Real-world performance may differ."
            )


# ==========================================
# TAB 4 - INTERACTIVE SECURITY ANALYTICS
# ==========================================

with tab4:
    st.header("Interactive Email Security Analytics")
    st.write(
        "Explore the emails analysed by this application. "
        "All charts are based on your saved prediction history, "
        "not on the model training dataset."
    )

    analytics_history = load_history().copy()

    if analytics_history.empty:
        st.info(
            "No analysed emails are saved yet. Analyse a few emails in the "
            "Email Detection tab, then return here to view the analytics."
        )
    else:
        # Prepare values safely for filtering and charting.
        analytics_history["Timestamp"] = pd.to_datetime(
            analytics_history["Timestamp"], errors="coerce"
        )
        analytics_history["Prediction"] = (
            analytics_history["Prediction"].fillna("UNKNOWN").astype(str).str.upper()
        )
        analytics_history["Phishing Risk Level"] = (
            analytics_history["Phishing Risk Level"]
            .fillna("UNKNOWN").astype(str).str.upper()
        )
        analytics_history["Phishing Risk Score"] = pd.to_numeric(
            analytics_history["Phishing Risk Score"], errors="coerce"
        )

        valid_dates = analytics_history["Timestamp"].dropna()
        filtered = analytics_history.copy()

        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            prediction_options = ["ALL"] + sorted(
                analytics_history["Prediction"].unique().tolist()
            )
            selected_prediction = st.selectbox(
                "Filter by classification", prediction_options, key="analytics_prediction_filter"
            )
        with filter_col2:
            risk_options = ["ALL"] + sorted(
                analytics_history["Phishing Risk Level"].unique().tolist()
            )
            selected_risk = st.selectbox(
                "Filter by phishing risk", risk_options, key="analytics_risk_filter"
            )
        with filter_col3:
            date_filter_enabled = st.checkbox(
                "Filter by date range", value=False, key="analytics_date_filter_enabled"
            )

        if selected_prediction != "ALL":
            filtered = filtered[filtered["Prediction"] == selected_prediction]
        if selected_risk != "ALL":
            filtered = filtered[filtered["Phishing Risk Level"] == selected_risk]

        if date_filter_enabled:
            if valid_dates.empty:
                st.warning("No valid timestamps are available for date filtering.")
            else:
                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()
                selected_dates = st.date_input(
                    "Choose analysis date range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    key="analytics_date_range"
                )
                if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
                    start_date, end_date = selected_dates
                    date_values = filtered["Timestamp"].dt.date
                    filtered = filtered[
                        date_values.between(start_date, end_date)
                    ]
                else:
                    st.caption("Select both a start date and an end date to apply the date filter.")

        st.divider()
        st.subheader("Analytics Summary")

        total_analysed = len(filtered)
        spam_total = int(filtered["Prediction"].eq("SPAM").sum())
        ham_total = int(filtered["Prediction"].eq("HAM").sum())
        high_risk_total = int(filtered["Phishing Risk Level"].eq("HIGH").sum())

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Emails Analysed", total_analysed)
        metric2.metric("Spam Emails", spam_total)
        metric3.metric("Ham Emails", ham_total)
        metric4.metric("High Phishing Risk", high_risk_total)

        if filtered.empty:
            st.warning("No records match the selected filters. Change or clear the filters.")
        else:
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("Spam vs Ham Distribution")
                classification_counts = (
                    filtered["Prediction"].value_counts()
                    .reindex(["SPAM", "HAM"], fill_value=0)
                )
                st.bar_chart(classification_counts)

            with chart_col2:
                st.subheader("Phishing Risk Distribution")
                risk_counts = (
                    filtered["Phishing Risk Level"].value_counts()
                    .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
                )
                st.bar_chart(risk_counts)

            st.divider()
            st.subheader("Email Analysis Trend")
            trend_data = filtered.dropna(subset=["Timestamp"]).copy()
            if trend_data.empty:
                st.info("No valid timestamps are available to draw the trend chart.")
            else:
                trend_data["Analysis Date"] = trend_data["Timestamp"].dt.date
                daily_trend = (
                    trend_data.groupby(["Analysis Date", "Prediction"])
                    .size().unstack(fill_value=0)
                )
                for category in ["SPAM", "HAM"]:
                    if category not in daily_trend.columns:
                        daily_trend[category] = 0
                daily_trend = daily_trend[["SPAM", "HAM"]].sort_index()
                st.line_chart(daily_trend)

            st.divider()
            st.subheader("Filtered Analysis Records")
            display_columns = [
                "Timestamp", "Subject", "Prediction",
                "Spam Probability (%)", "Phishing Risk Score",
                "Phishing Risk Level"
            ]
            st.dataframe(
                filtered[display_columns].sort_values(
                    "Timestamp", ascending=False, na_position="last"
                ),
                width="stretch",
                hide_index=True
            )

            st.download_button(
                label="Download Filtered Analytics (CSV)",
                data=filtered[display_columns].to_csv(index=False).encode("utf-8"),
                file_name="email_security_filtered_analytics.csv",
                mime="text/csv",
                key="download_filtered_analytics"
            )

        st.caption(
            "These charts describe the saved emails analysed in this application. "
            "They do not measure model accuracy or independently verified phishing rates."
        )


# ==========================================
# APPLICATION FOOTER
# ==========================================

st.divider()
st.caption(
    "MCA Project | Intelligent Email Security and "
    "Spam Detection System Using Machine Learning "
    "and Explainable AI"
)
