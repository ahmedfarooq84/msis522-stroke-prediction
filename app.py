import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Stroke Prediction Workflow", layout="wide")

BASE_DIR = Path(__file__).resolve().parent

def resolve_path(*candidates):
    for candidate in candidates:
        p = BASE_DIR / candidate
        if p.exists():
            return p
    return BASE_DIR / candidates[0]

DATA_PATH = resolve_path("data/healthcare-dataset-stroke-data.csv", "healthcare-dataset-stroke-data.csv")
MODELS_DIR = resolve_path("models")
OUTPUTS_DIR = resolve_path("outputs")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    return df

@st.cache_resource
def load_artifacts():
    artifacts = {}
    artifacts["logistic"] = joblib.load(MODELS_DIR / "logistic_model.pkl")
    artifacts["decision_tree"] = joblib.load(MODELS_DIR / "decision_tree_model.pkl")
    artifacts["random_forest"] = joblib.load(MODELS_DIR / "random_forest_model.pkl")
    artifacts["xgboost"] = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    artifacts["mlp"] = tf.keras.models.load_model(MODELS_DIR / "mlp_model.keras")
    artifacts["preprocessor"] = joblib.load(MODELS_DIR / "preprocessor.pkl")
    artifacts["feature_names"] = joblib.load(MODELS_DIR / "feature_names.pkl")
    return artifacts

@st.cache_data
def load_metrics():
    metrics_path = OUTPUTS_DIR / "metrics_summary.csv"
    return pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()

@st.cache_data
def load_best_params():
    params_path = OUTPUTS_DIR / "best_params.json"
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def show_image_if_exists(relative_path, caption):
    img_path = OUTPUTS_DIR / relative_path
    if img_path.exists():
        st.image(str(img_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Missing file: {img_path}")

def build_default_input(df):
    defaults = {}
    for col in df.columns:
        if col == "stroke":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            defaults[col] = float(df[col].median()) if df[col].notna().any() else 0.0
        else:
            mode_vals = df[col].mode(dropna=True)
            defaults[col] = mode_vals.iloc[0] if len(mode_vals) else ""
    return defaults

def make_input_ui(df, defaults):
    st.subheader("Set Patient Features")
    c1, c2 = st.columns(2)

    with c1:
        age = st.slider("Age", 0, 100, int(round(defaults.get("age", 45))))
        avg_glucose_level = st.slider(
            "Average Glucose Level",
            float(max(40.0, df["avg_glucose_level"].min())),
            float(min(300.0, df["avg_glucose_level"].max())),
            float(defaults.get("avg_glucose_level", 100.0)),
        )
        bmi_default = float(defaults.get("bmi", 28.0))
        bmi = st.slider(
            "BMI",
            float(max(10.0, np.nanmin(df["bmi"]))),
            float(min(70.0, np.nanmax(df["bmi"]))),
            float(bmi_default if not np.isnan(bmi_default) else 28.0),
        )
        hypertension = st.selectbox("Hypertension", [0, 1], index=int(defaults.get("hypertension", 0)))
        heart_disease = st.selectbox("Heart Disease", [0, 1], index=int(defaults.get("heart_disease", 0)))

    with c2:
        gender = st.selectbox("Gender", sorted(df["gender"].dropna().unique().tolist()))
        ever_married = st.selectbox("Ever Married", sorted(df["ever_married"].dropna().unique().tolist()))
        work_type = st.selectbox("Work Type", sorted(df["work_type"].dropna().unique().tolist()))
        residence_type = st.selectbox("Residence Type", sorted(df["Residence_type"].dropna().unique().tolist()))
        smoking_status = st.selectbox("Smoking Status", sorted(df["smoking_status"].dropna().unique().tolist()))

    input_row = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }])
    return input_row

def predict_probability(model_choice, artifacts, input_row):
    if model_choice == "Logistic Regression":
        return float(artifacts["logistic"].predict_proba(input_row)[:, 1][0])
    if model_choice == "Decision Tree":
        return float(artifacts["decision_tree"].predict_proba(input_row)[:, 1][0])
    if model_choice == "Random Forest":
        return float(artifacts["random_forest"].predict_proba(input_row)[:, 1][0])
    if model_choice == "XGBoost":
        return float(artifacts["xgboost"].predict_proba(input_row)[:, 1][0])
    processed = artifacts["preprocessor"].transform(input_row)
    if hasattr(processed, "toarray"):
        processed = processed.toarray()
    return float(artifacts["mlp"].predict(processed, verbose=0)[0][0])

def render_custom_shap_waterfall(artifacts, input_row):
    st.subheader("Local SHAP Explanation for Your Custom Input")
    st.caption("The waterfall plot below explains the custom prediction using the best tree-based model: XGBoost.")

    transformed = artifacts["preprocessor"].transform(input_row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    xgb_model = artifacts["xgboost"].named_steps["model"]
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(transformed)

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = np.array(base_value).flatten()[0]

    explanation = shap.Explanation(
        values=np.array(shap_values)[0],
        base_values=base_value,
        data=transformed[0],
        feature_names=artifacts["feature_names"]
    )

    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, show=False)
    st.pyplot(fig, clear_figure=True)

df = load_data()
artifacts = load_artifacts()
metrics_df = load_metrics()
best_params = load_best_params()
defaults = build_default_input(df)

st.title("MSIS 522 — Complete Data Science Workflow")
st.subheader("Stroke Prediction with Descriptive Analytics, Predictive Modeling, Explainability, and Deployment")

tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Summary",
    "Descriptive Analytics",
    "Model Performance",
    "Explainability & Interactive Prediction"
])

with tab1:
    st.header("Executive Summary")
    st.markdown("""
This project analyzes a healthcare stroke prediction dataset containing demographic, lifestyle, and medical features for individual patients. The modeling objective is to predict whether a patient is likely to experience a stroke, making this a binary classification problem. The dataset includes variables such as age, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, and smoking status.

This prediction task matters because stroke is one of the leading causes of mortality and long-term disability worldwide. Identifying high-risk patients earlier can help support preventive intervention, better resource allocation, and more targeted follow-up. In healthcare settings, predictive analytics can assist clinicians and analysts by surfacing patterns that may not be obvious from manual review alone.

The analysis began with descriptive analytics to understand the structure of the dataset, class imbalance, and key feature patterns. The target variable was highly imbalanced, so model performance was evaluated using metrics such as F1-score and AUC rather than accuracy alone. Several visualizations suggested that age and glucose level were particularly important variables, while factors such as BMI and smoking status added additional context.

Five predictive models were trained and compared: Logistic Regression, Decision Tree, Random Forest, XGBoost, and a Multi-Layer Perceptron. Among these, XGBoost achieved the strongest overall performance based on F1-score, making it the best choice for this imbalanced classification task. SHAP explainability was then used to understand both global feature importance and individual predictions, helping make the model more transparent and useful for decision-making.
""")

with tab2:
    st.header("Descriptive Analytics")
    show_image_if_exists("eda/target_distribution.png",
        "The target distribution is highly imbalanced, with far more non-stroke cases than stroke cases. This makes accuracy alone a misleading metric and motivates the use of F1-score, recall, and AUC in later modeling.")
    show_image_if_exists("eda/age_vs_stroke.png",
        "Patients who experienced strokes tend to be older than those who did not. This suggests age is one of the strongest potential predictors of stroke risk.")
    show_image_if_exists("eda/glucose_vs_stroke.png",
        "Stroke cases tend to have higher average glucose levels than non-stroke cases. This indicates glucose level may contribute meaningful predictive signal in the classification models.")
    show_image_if_exists("eda/bmi_vs_stroke.png",
        "BMI shows overlap between classes, so it may not be a dominant predictor by itself. Even so, it may still add useful signal when combined with other clinical features.")
    show_image_if_exists("eda/smoking_vs_stroke.png",
        "Smoking-related groups show some variation in stroke occurrence, but the pattern is weaker than age or glucose. This suggests smoking status may play a supporting role rather than being a single dominant driver.")
    show_image_if_exists("eda/correlation_heatmap.png",
        "The heatmap shows that age has one of the strongest relationships with stroke among the numerical variables. It also suggests there is no severe multicollinearity among the main numeric predictors.")

with tab3:
    st.header("Model Performance")
    if not metrics_df.empty:
        st.subheader("Model Comparison Table")
        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.warning("metrics_summary.csv not found.")

    show_image_if_exists("model_plots/f1_comparison.png",
        "XGBoost achieved the highest F1-score, making it the strongest overall model for this imbalanced classification task. Logistic Regression achieved a slightly higher AUC than some models, but its F1-score was lower, which matters more here.")
    show_image_if_exists("roc_curves/roc_curve_comparison.png",
        "ROC curves compare how well each model separates stroke from non-stroke cases across thresholds. A higher curve and larger AUC indicate better discrimination.")
    show_image_if_exists("mlp/mlp_loss_curve.png",
        "The MLP training history shows how training and validation loss changed over time. This helps assess whether the model learned effectively or showed signs of overfitting.")

    st.subheader("Best Hyperparameters")
    if best_params:
        st.json(best_params)
    else:
        st.warning("best_params.json not found.")

    st.markdown("""
**Comparison Summary**

XGBoost delivered the best overall performance based on F1-score, which is the most important comparison metric in this imbalanced stroke classification problem. This suggests the dataset contains nonlinear relationships that are better captured by boosted tree models than by a simple linear baseline.

There is still a trade-off between predictive performance and interpretability. Logistic Regression and Decision Trees are easier to explain directly, while XGBoost is more complex but offers stronger classification performance. For this project, XGBoost is the most appropriate deployment model because it balances predictive quality with explainability through SHAP.
""")

with tab4:
    st.header("Explainability & Interactive Prediction")

    st.subheader("Global SHAP Explainability")
    show_image_if_exists("shap/shap_summary.png",
        "The SHAP summary plot ranks features by overall influence and shows whether high or low values increase predicted stroke risk. Features near the top of the plot are the most important globally.")
    show_image_if_exists("shap/shap_bar.png",
        "The SHAP bar plot shows the average absolute contribution of each feature across the test set. This gives a concise and stakeholder-friendly ranking of what the model relies on most.")

    st.markdown("""
The SHAP results help explain the model in a way that is useful for decision-makers. Features such as age, glucose level, and cardiovascular indicators often carry the strongest influence because they reflect underlying stroke risk factors. This makes the model not only predictive, but also more transparent and easier to justify in a healthcare context.
""")

    st.subheader("Interactive Prediction")
    model_choice = st.selectbox(
        "Choose a model for prediction",
        ["XGBoost", "Logistic Regression", "Decision Tree", "Random Forest", "MLP"]
    )

    input_row = make_input_ui(df, defaults)

    if st.button("Generate Prediction"):
        prob = predict_probability(model_choice, artifacts, input_row)
        pred = 1 if prob >= 0.5 else 0

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Class", "Stroke" if pred == 1 else "No Stroke")
        with c2:
            st.metric("Predicted Stroke Probability", f"{prob:.3f}")

        st.dataframe(input_row, use_container_width=True)

        render_custom_shap_waterfall(artifacts, input_row)
