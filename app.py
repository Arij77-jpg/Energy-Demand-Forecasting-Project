import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Energy Demand Forecasting", layout="wide")
st.title("⚡ Energy Demand Forecasting (24h Forecast & Consumption Level)")

@st.cache_resource
def load_artifacts():
    reg_model = joblib.load("models/best_reg_24h.joblib")
    clf_model = joblib.load("models/best_clf_level.joblib")
    feature_cols = joblib.load("models/feature_columns.joblib")
    return reg_model, clf_model, feature_cols

reg_model, clf_model, feature_cols = load_artifacts()

st.write("Upload a CSV file containing the **23 input features** to generate 24-hour forecasts and consumption level predictions.")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df_in = pd.read_csv(uploaded_file)
    missing = [c for c in feature_cols if c not in df_in.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
    else:
        X_in = df_in[feature_cols]
        preds_24h = reg_model.predict(X_in)
        preds_clf = clf_model.predict(X_in)

        st.subheader("Consumption Level Prediction")
        st.write(pd.DataFrame({"Predicted_Consumption_Level": preds_clf}).head(10))

        st.subheader("24-Hour Ahead Forecast (First Row)")
        forecast_df = pd.DataFrame({
            "Hour_Ahead": [f"t+{h:02d}h" for h in range(1, 25)],
            "Predicted_kW": preds_24h[0]
        })
        st.line_chart(forecast_df.set_index("Hour_Ahead"))
        st.dataframe(forecast_df)
