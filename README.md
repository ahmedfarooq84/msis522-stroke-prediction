# Stroke Prediction -- End-to-End Data Science Workflow

This project implements a complete data science workflow for predicting
stroke risk using a healthcare dataset. The workflow includes
exploratory data analysis, predictive modeling, model explainability,
and deployment through a Streamlit web application.

## Project Overview

The project follows a full machine learning pipeline:

1.  Descriptive Analytics
2.  Predictive Modeling
3.  Model Explainability
4.  Interactive Deployment (Streamlit)

The final result is an interactive web application where users can
explore the dataset, view model performance, and generate stroke
predictions.

## Dataset

The dataset used is the Healthcare Stroke Dataset.

Target variable:

stroke

0 = No Stroke\
1 = Stroke Occurred

### Key Features

-   age
-   hypertension
-   heart_disease
-   avg_glucose_level
-   bmi
-   gender
-   ever_married
-   work_type
-   Residence_type
-   smoking_status

These features represent demographic and medical factors that may
influence stroke risk.

## Project Structure

msis522-hw1-stroke/ │ ├── data/ │ └── healthcare-dataset-stroke-data.csv
│ ├── notebooks/ │ ├── stroke_part1_descriptive_analytics.ipynb │ ├──
stroke_part2_predictive_analytics.ipynb │ └──
stroke_part3_shap_explainability.ipynb │ ├── models/ │ ├──
logistic_model.pkl │ ├── decision_tree_model.pkl │ ├──
random_forest_model.pkl │ ├── xgboost_model.pkl │ └── mlp_model.keras │
├── outputs/ │ ├── eda/ │ ├── shap/ │ └── model_plots/ │ ├── app.py ├──
requirements.txt └── README.md

## Descriptive Analytics

Exploratory analysis was performed to understand the dataset.
Visualizations include:

-   Target distribution
-   Age vs stroke risk
-   Glucose level vs stroke risk
-   BMI vs stroke risk
-   Smoking status vs stroke risk
-   Correlation heatmap

These plots help identify relationships between features and the target
variable.

## Predictive Modeling

Five machine learning models were trained and compared:

-   Logistic Regression
-   Decision Tree
-   Random Forest
-   XGBoost
-   Multi-Layer Perceptron (MLP)

Performance was evaluated using:

-   Accuracy
-   Precision
-   Recall
-   F1 Score
-   AUC

## Model Explainability

SHAP (SHapley Additive Explanations) was used to interpret the
predictions of the best-performing model. This helps identify which
features contribute most strongly to stroke risk.

## Streamlit Application

A Streamlit web application was developed to present the results
interactively.

The app allows users to:

-   Explore descriptive analytics
-   Compare model performance
-   View explainability results
-   Enter patient information and predict stroke risk

## Running the Project Locally

Clone the repository:

git clone `<repository-url>`{=html} cd msis522-hw1-stroke

Install dependencies:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

The app will open in your browser at:

http://localhost:8501

## Author

MSIS 522 -- Data Science Workflow Assignment
