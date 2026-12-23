"""
CS-402L Lab 12
Streamlit interface for the saved bicycle rental prediction pipelines.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "models.joblib"

st.set_page_config(
    page_title="Bicycle Rental Demand Predictor",
    page_icon="🚲",
    layout="centered"
)


@st.cache_resource
def load_models():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. First run: python train_model.py"
        )
    return joblib.load(MODEL_PATH)


st.title("🚲 Bicycle Rental Demand Predictor")
st.write(
    "This tool is designed for bicycle rental operators who need to plan "
    "staffing and bicycle availability. It estimates hourly rentals and "
    "separately predicts whether demand may reach the capacity threshold."
)

try:
    bundle = load_models()
except Exception as error:
    st.error(str(error))
    st.info("Open a terminal in the project folder and run the training steps.")
    st.stop()

CUTOFF = bundle["cutoff"]
st.info(
    f"**Capacity threshold:** {CUTOFF} rentals per hour. "
    f"The alert model predicts whether demand is likely to be "
    f"{CUTOFF} or more."
)

st.subheader("Enter hourly conditions")
st.caption(
    "The temperature, humidity and wind-speed fields use the normalized "
    "0–1 scales supplied by the original UCI dataset, not physical units."
)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        season = st.selectbox(
            "Season", [1, 2, 3, 4],
            format_func=lambda x: {
                1: "1 – Winter", 2: "2 – Spring",
                3: "3 – Summer", 4: "4 – Fall"
            }[x]
        )
        month = st.number_input("Month (1–12)", min_value=1, max_value=12, value=6, step=1)
        hour = st.number_input("Hour (0–23)", min_value=0, max_value=23, value=8, step=1)
        weekday = st.selectbox(
            "Weekday (0 = Sunday, 6 = Saturday)",
            list(range(7)), index=1
        )
        holiday = st.selectbox("Holiday? (0 = No, 1 = Yes)", [0, 1])

    with col2:
        workingday = st.selectbox("Working day? (0 = No, 1 = Yes)", [0, 1], index=1)
        weather = st.selectbox(
            "Weather situation",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "1 – Clear / partly cloudy",
                2: "2 – Mist / cloudy",
                3: "3 – Light rain / snow",
                4: "4 – Heavy rain / snow"
            }[x]
        )
        temp = st.number_input(
            "Normalized temperature (0–1)",
            min_value=0.0, max_value=1.0, value=0.50, step=0.01
        )
        atemp = st.number_input(
            "Normalized feels-like temperature (0–1)",
            min_value=0.0, max_value=1.0, value=0.50, step=0.01
        )
        humidity = st.number_input(
            "Normalized humidity (0–1)",
            min_value=0.0, max_value=1.0, value=0.50, step=0.01
        )
        windspeed = st.number_input(
            "Normalized wind speed (0–1)",
            min_value=0.0, max_value=1.0, value=0.20, step=0.01
        )

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    # Clear any earlier output before validating a new submission.
    st.session_state.pop("prediction_result", None)

    values = {
        "season": season,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weather,
        "temp": temp,
        "atemp": atemp,
        "hum": humidity,
        "windspeed": windspeed
    }

    invalid_fields = [
        name for name, value in values.items()
        if value is None or not np.isfinite(float(value))
    ]

    if invalid_fields:
        st.error("Please correct these fields: " + ", ".join(invalid_fields))
    else:
        # Preserve the exact training feature order.
        input_row = pd.DataFrame(
            [[values[column] for column in bundle["input_columns"]]],
            columns=bundle["input_columns"]
        )

        estimate = float(bundle["regression_model"].predict(input_row)[0])
        alert = int(bundle["classifier_model"].predict(input_row)[0])
        estimate = max(0.0, estimate)

        st.session_state["prediction_result"] = {
            "estimate": estimate,
            "alert": alert
        }

if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    st.divider()
    st.subheader("Prediction results")

    left, right = st.columns(2)
    with left:
        st.metric("Estimated hourly rentals", f"{result['estimate']:.0f} bikes")
        st.caption("Model: Linear Regression")
    with right:
        if result["alert"] == 1:
            st.error(f"CAPACITY ALERT: demand may reach {CUTOFF} rentals.")
        else:
            st.success(f"Below capacity: demand is predicted below {CUTOFF}.")
        st.caption(f"Model: {bundle['classifier_name']}")

    if (result["estimate"] >= CUTOFF) != (result["alert"] == 1):
        st.warning(
            "The estimate and alert disagree. The models learned different "
            "objectives: one predicts a number, while the other predicts a "
            "category. Check recent demand and actual bicycle availability "
            "before making an operational decision."
        )
    else:
        st.info(
            "Both model outputs give a consistent indication around the "
            "selected capacity threshold. Check live operating conditions "
            "before acting."
        )

    st.caption(
        "Limitation: the models learn patterns from historical Washington, "
        "D.C. rental data from 2011–2012. Conditions, user behaviour and "
        "fleet capacity may differ at another location or today."
    )

st.divider()
st.caption(
    "Educational machine-learning demonstration | UCI Bike Sharing Dataset"
)
