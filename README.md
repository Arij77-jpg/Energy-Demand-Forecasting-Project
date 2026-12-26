# Energy Demand Forecasting Project

End-to-end energy demand forecasting pipeline built on the **Individual Household Electric Power Consumption** dataset (UCI ML Repository, ID `235`).

## Notebooks

- `01_Data_Prep_and_Unsupervised.ipynb` — Data loading & cleaning, hourly resampling, exploratory data analysis (EDA), feature engineering & target creation, daily profile dimensionality reduction (PCA, t-SNE) & clustering (K-Means vs. Hierarchical), and anomaly detection (Isolation Forest vs. DBSCAN).

## Pipeline Outputs

- `hourly_power_cleaned.csv` — Cleaned hourly consumption data (`34,589 × 7`)
- `hourly_features_ready.csv` — Engineered time/lag/rolling features and multi-step forecast targets (`34,397 × 46`)
- `clean_hourly_data.csv` — Final dataset with cluster labels and anomaly flags (`34,368 × 48`)
