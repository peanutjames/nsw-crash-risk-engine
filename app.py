import joblib
import pandas as pd
import streamlit as st

from src.cleaner import FEATURE_COLS


@st.cache_resource  # load the file once, not on every click
def load_saved():
    return joblib.load("models/models.joblib")


saved = load_saved()
data = saved["data"]

st.title("Crash severity explorer")
st.write("Given a police-reported crash, the chance someone is killed or seriously injured.")

choices = {}
for col in FEATURE_COLS:
    options = sorted(data[col].dropna().unique())
    most_common = data[col].mode()[0]
    choices[col] = st.sidebar.selectbox(col, options, index=options.index(most_common))

scenario = pd.DataFrame([choices])

left, right = st.columns(2)
for column, label, key in [(left, "GLM", "glm"), (right, "LightGBM", "lgbm")]:
    probability = saved[key].predict_proba(scenario)[0, 1]
    column.metric(label, f"{probability:.1%}")

key_cols = ["RUM - code", "Key TU type", "Other TU type", "speed_limit_kph"]
similar = (data[key_cols] == scenario[key_cols].iloc[0]).all(axis=1).sum()
st.write(f"Training crashes with this crash type, vehicles and speed limit: {similar:,}")
if similar < 30:
    st.warning("Very few similar crashes, so treat these predictions with caution.")

st.caption("Associations only, not causes. Not an insurance price.")