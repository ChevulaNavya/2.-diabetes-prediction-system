import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Diabetes Prediction System", page_icon="🩺", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "synthetic_diabetes_demo_dataset.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "diabetes_models.joblib")

NUMERIC = ["Age", "BMI", "Glucose", "HbA1c", "BloodPressure"]
CATEGORICAL = ["Gender", "Hypertension", "HeartDisease", "Smoking", "PhysicalActivity"]
FEATURES = NUMERIC + CATEGORICAL

# Six main outputs: diabetes type + five complication predictions.
# Overall ComplicationRisk is also included as an additional seventh output.
TARGETS = [
    "DiabetesType", "KidneyDisease", "EyeDisease", "Neuropathy",
    "CardiovascularDisease", "HypertensionRisk", "ComplicationRisk"
]
TARGET_LABELS = {
    "DiabetesType": "Diabetes type",
    "KidneyDisease": "Kidney disease",
    "EyeDisease": "Diabetic eye disease",
    "Neuropathy": "Diabetic neuropathy",
    "CardiovascularDisease": "Cardiovascular disease",
    "HypertensionRisk": "Hypertension risk",
    "ComplicationRisk": "Overall complication risk",
}

@st.cache_resource
def train_models():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Dataset file is missing. Keep synthetic_diabetes_demo_dataset.csv "
            "in the same folder as app.py."
        )
    data = pd.read_csv(DATA_PATH)
    required = FEATURES + TARGETS
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])

    models, scores = {}, {}
    for target in TARGETS:
        usable = data[FEATURES + [target]].dropna(subset=[target]).copy()
        if usable[target].nunique() < 2:
            continue
        X = usable[FEATURES]
        y = usable[target].astype(str)
        # Keep training deterministic and use a held-out split for a basic demo score.
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=180, max_depth=10, min_samples_leaf=2,
                class_weight="balanced", random_state=42
            ))
        ])
        model.fit(X_train, y_train)
        scores[target] = accuracy_score(y_test, model.predict(X_test))
        # Refit on all available demonstration rows for the deployed demo model.
        model.fit(X, y)
        models[target] = model

    if len(models) != len(TARGETS):
        unavailable = [t for t in TARGETS if t not in models]
        raise ValueError(f"Cannot train these targets (need at least two classes): {unavailable}")
    return models, scores, len(data)

def chatbot_reply(question):
    q = question.lower()
    if any(word in q for word in ["hba1c", "a1c"]):
        return ("HbA1c is a blood test that reflects average blood glucose over roughly "
                "the previous 2–3 months. A clinician should interpret the result in context.")
    if "glucose" in q or "blood sugar" in q:
        return ("Blood glucose is the amount of sugar in the blood. Its interpretation depends "
                "on whether the test was fasting, after a meal, or random. Please discuss results "
                "with a qualified healthcare professional.")
    if "bmi" in q:
        return ("BMI is calculated from weight and height. It is a screening measure and does not "
                "diagnose diabetes or predict complications on its own.")
    if "kidney" in q:
        return ("Diabetes-related kidney assessment commonly involves urine albumin and kidney "
                "function blood tests such as eGFR. This demo cannot assess kidney health.")
    if "eye" in q or "retinopathy" in q:
        return ("Diabetic retinopathy is an eye condition associated with diabetes. Regular "
                "comprehensive dilated eye examinations are important.")
    if "neuropathy" in q or "nerve" in q:
        return ("Diabetic neuropathy refers to nerve damage associated with diabetes. New numbness, "
                "tingling, burning, or weakness should be assessed by a clinician.")
    if "heart" in q or "cardio" in q:
        return ("Diabetes can increase cardiovascular risk. A clinician may review blood pressure, "
                "cholesterol, smoking, kidney health, and other risk factors.")
    if "hypertension" in q or "blood pressure" in q:
        return ("Blood pressure should be measured correctly and interpreted across appropriate "
                "readings. A single value is not enough for a diagnosis.")
    if "diagnos" in q or "accurate" in q or "real" in q:
        return ("This application is an academic demonstration trained on synthetic data. It is "
                "not clinically validated and must not be used for diagnosis or treatment decisions.")
    return ("I can explain diabetes, HbA1c, glucose, BMI, kidney disease, eye disease, neuropathy, "
            "cardiovascular health, and blood pressure. Ask me about one of these topics. "
            "I provide general education, not medical diagnosis.")

st.title("🩺 Diabetes Type & Multi-Complication Prediction")
st.caption("Academic demonstration • Runs locally • No API key required")

with st.sidebar:
    st.header("About this project")
    st.write("Enter patient information to view model-generated outputs.")
    st.warning(
        "This demo uses a synthetic dataset. Results are illustrative only, "
        "not medical diagnoses or validated clinical risk estimates."
    )
    st.write("No information is sent to an external AI service.")

try:
    models, scores, n_rows = train_models()
except Exception as exc:
    st.error(f"App setup error: {exc}")
    st.stop()

st.success(f"Demo models ready • Training dataset: {n_rows:,} synthetic rows")
with st.expander("Model evaluation (synthetic hold-out data)"):
    score_df = pd.DataFrame([
        {"Prediction": TARGET_LABELS[t], "Demo test accuracy": f"{scores[t]*100:.1f}%"}
        for t in TARGETS
    ])
    st.dataframe(score_df, use_container_width=True, hide_index=True)
    st.caption("These scores measure fit to generated labels only; they do not indicate clinical performance.")

st.subheader("1. Enter patient details")
with st.form("patient_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=110, value=45)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=27.0, step=0.1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=30, max_value=600, value=125)
    with c2:
        hba1c = st.number_input("HbA1c (%)", min_value=3.0, max_value=25.0, value=6.5, step=0.1)
        bp = st.number_input("Blood pressure (diastolic, mmHg)", min_value=30, max_value=200, value=80)
        hypertension = st.selectbox("Known hypertension?", ["No", "Yes"])
        heart = st.selectbox("Known heart disease?", ["No", "Yes"])
    with c3:
        smoking = st.selectbox("Smoking?", ["No", "Yes"])
        activity = st.selectbox("Physical activity", ["Low", "Moderate", "High"])
        st.info("Enter measured or patient-reported values. Do not guess missing medical values.")
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    patient = pd.DataFrame([{
        "Age": age, "Gender": gender, "BMI": bmi, "Glucose": glucose,
        "HbA1c": hba1c, "BloodPressure": bp, "Hypertension": hypertension,
        "HeartDisease": heart, "Smoking": smoking, "PhysicalActivity": activity
    }])
    st.subheader("2. Prediction results")
    results = {}
    for target in TARGETS:
        prediction = str(models[target].predict(patient[FEATURES])[0])
        results[target] = prediction

    # Main six outputs: diabetes type + five complications.
    st.markdown("**Diabetes classification**")
    st.metric("Predicted diabetes category", results["DiabetesType"])

    st.markdown("**Five complication model outputs**")
    complication_targets = [
        "KidneyDisease", "EyeDisease", "Neuropathy",
        "CardiovascularDisease", "HypertensionRisk"
    ]
    cards = st.columns(3)
    for i, target in enumerate(complication_targets):
        with cards[i % 3]:
            st.metric(TARGET_LABELS[target], results[target])

    st.markdown("**Additional overall complication output**")
    st.metric("Overall complication risk category", results["ComplicationRisk"])

    st.caption(
        "These are model classifications from synthetic training data, not medical diagnoses. "
        "Do not use them to start, stop, or change treatment."
    )

    report = pd.DataFrame([
        {"Output": TARGET_LABELS[t], "Model result": results[t]}
        for t in TARGETS
    ])
    st.download_button(
        "Download prediction report (CSV)",
        report.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_prediction_report.csv",
        mime="text/csv"
    )

st.divider()
st.subheader("3. Offline diabetes information chatbot")
st.write("This is a small rule-based educational chatbot. It works without API keys or internet access.")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.write(item["content"])

question = st.chat_input("Ask about HbA1c, glucose, BMI, kidney, eyes, nerves, heart, or blood pressure...")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    answer = chatbot_reply(question)
    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.rerun()

st.divider()
st.caption("For educational use only. Clinical assessment requires validated data and qualified healthcare professionals.")
