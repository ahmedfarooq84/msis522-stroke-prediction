# MSIS 522 HW1 — Stroke Prediction Streamlit App

## Project Structure
```text
.
├── app.py
├── requirements.txt
├── healthcare-dataset-stroke-data.csv or data/healthcare-dataset-stroke-data.csv
├── models/
│   ├── logistic_model.pkl
│   ├── decision_tree_model.pkl
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   ├── mlp_model.keras
│   ├── preprocessor.pkl
│   └── feature_names.pkl
└── outputs/
    ├── eda/
    ├── model_plots/
    ├── mlp/
    ├── roc_curves/
    └── shap/
```

## How to run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Run Parts 1–3 first so the models and plots are created.
- The app loads saved models and images; it does not retrain models on the fly.
