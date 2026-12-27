
# Energy Demand Forecasting Project

End-to-end energy demand forecasting pipeline built on the **Individual Household Electric Power Consumption** dataset (UCI ML Repository, ID `235`).

## Live Demo
Try the deployed Streamlit app here:
👉 [Energy Demand Forecasting App](https://energy-demand-forecasting-project-x9nbtsebrnrvqycjr37qqr.streamlit.app)

## Notebooks
- `01_Data_Prep_and_Unsupervised.ipynb` — Data loading & cleaning, hourly resampling, EDA, feature engineering & target creation, PCA/t-SNE, clustering (K-Means vs. Hierarchical), and anomaly detection (Isolation Forest vs. DBSCAN).
- `02_Modeling_and_Deployment.ipynb` — Model training, comparison (XGBoost vs. LightGBM), and export.
- `03_Explainability_and_Analysis.ipynb` — Feature importance, residual analysis, hourly MAE, and confusion matrix.

## Pipeline Outputs & App Files
- `clean_hourly_data.csv` — Final hourly dataset with engineered features, cluster labels, and anomaly flags (`34,368 × 48`).
- `models/` — Trained LightGBM models (`best_reg_24h.joblib`, `best_clf_level.joblib`, `feature_columns.joblib`).
- `app.py` — Streamlit web application for 24-hour forecasts and consumption level predictions.
- `requirements.txt` & `runtime.txt` — Deployment configuration (`Python 3.11`).
