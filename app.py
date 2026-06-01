# ============================================================
# Streamlit app for next-measurement hypoglycemia risk prediction
# 12-feature LightGBM prototype
# Research demonstration only
# ============================================================

import json
from time import sleep
import warnings

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# Basic settings
# ============================================================

warnings.simplefilter(action="ignore", category=FutureWarning)

MODEL_PATH = "lgbm_12feature_hypoglycemia_pipeline.pkl"
FEATURE_PATH = "features_12.json"
THRESHOLD_PATH = "threshold_12feature.json"


# ============================================================
# Load model and configuration
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_features_and_threshold():
    with open(FEATURE_PATH, "r", encoding="utf-8") as f:
        features = json.load(f)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        threshold_info = json.load(f)

    threshold = float(threshold_info["threshold"])
    return features, threshold


model = load_model()
FEATURES, THRESHOLD = load_features_and_threshold()


# ============================================================
# App
# ============================================================

def run():

    st.set_page_config(
        page_title="Pediatric T1D Hypoglycemia Risk Prediction",
        page_icon="🩸",
        layout="wide"
    )

    # Custom CSS
    st.markdown(
        """
        <style>
        .main-title {
            font-size: 34px;
            font-weight: 800;
            color: #1f2937;
            text-align: center;
            margin-bottom: 0.3rem;
        }
        .subtitle {
            font-size: 15px;
            color: #6b7280;
            text-align: center;
            margin-bottom: 1.2rem;
        }
        .warning-box {
            padding: 1rem 1.2rem;
            border-radius: 0.6rem;
            background-color: #fff8db;
            color: #7a4b00;
            border: 1px solid #f5d98b;
            font-size: 15px;
            line-height: 1.6;
            margin-bottom: 1.2rem;
        }
        .info-box {
            padding: 1rem 1.2rem;
            border-radius: 0.6rem;
            background-color: #f3f7ff;
            color: #1f2937;
            border: 1px solid #dbeafe;
            font-size: 15px;
            line-height: 1.6;
            margin-bottom: 1.2rem;
        }
        .section-header {
            font-size: 22px;
            font-weight: 700;
            color: #111827;
            margin-top: 0.8rem;
            margin-bottom: 0.8rem;
        }
        .result-high {
            padding: 1rem;
            border-radius: 0.6rem;
            background-color: #fee2e2;
            color: #991b1b;
            border: 1px solid #fecaca;
            font-size: 18px;
            font-weight: 700;
            text-align: center;
        }
        .result-low {
            padding: 1rem;
            border-radius: 0.6rem;
            background-color: #dcfce7;
            color: #166534;
            border: 1px solid #bbf7d0;
            font-size: 18px;
            font-weight: 700;
            text-align: center;
        }
        .small-note {
            font-size: 13px;
            color: #6b7280;
            line-height: 1.6;
        }
        div[data-testid="stNumberInput"] {
            padding: 0.6rem;
            border: 1px solid rgba(0,0,0,0.10);
            border-radius: 0.55rem;
            background-color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Header
    st.markdown(
        '<div class="main-title">Hypoglycemia Risk Prediction in Hospitalized Children and Adolescents With Type 1 Diabetes 🩸</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">A research prototype for next-measurement hypoglycemia risk estimation using a 12-feature workflow-compatible machine-learning model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="warning-box">
        This prototype is intended for research demonstration only. It has not been externally validated,
        prospectively evaluated, integrated into the electronic health record system, or approved for clinical decision-making.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-box">
        This interface estimates the predicted probability of <b>next-measurement hypoglycemia</b>
        in hospitalized children and adolescents with type 1 diabetes. Blood glucose values should be entered in
        <b>mmol/L</b>, consistent with model training.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("---")

    # ========================================================
    # Input form
    # ========================================================

    with st.form("hypoglycemia_prediction_form"):

        st.markdown(
            '<div class="section-header">Glucose trajectory</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns([1, 1, 1])

        with c1:
            BG = st.slider(
                "Current BG (mmol/L)",
                min_value=1.0,
                max_value=35.0,
                value=6.7,
                step=0.1
            )

            MINBG = st.slider(
                "Minimum previous BG, MINBG (mmol/L)",
                min_value=1.0,
                max_value=35.0,
                value=4.4,
                step=0.1
            )

        with c2:
            PBG = st.slider(
                "Previous BG, PBG (mmol/L)",
                min_value=1.0,
                max_value=35.0,
                value=8.3,
                step=0.1
            )

            MAXBG = st.slider(
                "Maximum previous BG, MAXBG (mmol/L)",
                min_value=1.0,
                max_value=35.0,
                value=13.9,
                step=0.1
            )

        with c3:
            CV = st.slider(
                "Coefficient of variation of prior BG, CV (%)",
                min_value=0.0,
                max_value=200.0,
                value=35.0,
                step=0.1
            )

        st.markdown(
            '<div class="section-header">Prior glycemic episodes</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns([1, 1, 1])

        with c1:
            NHypo = st.slider(
                "Number of prior hypoglycemic episodes, NHypo",
                min_value=0,
                max_value=100,
                value=0,
                step=1
            )

        with c2:
            NHyper = st.slider(
                "Number of prior hyperglycemic episodes, NHyper",
                min_value=0,
                max_value=100,
                value=1,
                step=1
            )

        with c3:
            Age = st.slider(
                "Age (years)",
                min_value=1,
                max_value=18,
                value=8,
                step=1
            )

        st.markdown(
            '<div class="section-header">Insulin, nutrition, and timing</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns([1, 1, 1])

        with c1:
            RAID = st.slider(
                "Rapid-acting insulin dose, RAID",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.1
            )

        with c2:
            Caloric = st.slider(
                "Caloric intake between BG measurements",
                min_value=0.0,
                max_value=3000.0,
                value=200.0,
                step=10.0
            )

        with c3:
            hour_of_day = st.slider(
                "Current BG measurement hour, 0–23",
                min_value=0,
                max_value=23,
                value=8,
                step=1,
                help=(
                    "Hour of the current/index BG measurement using a 24-hour clock. "
                    "For example, enter 3 for 03:00, 8 for 08:00, and 15 for 15:00."
                )
            )

        # ====================================================
        # Time interval on the left; Predict button centered
        # ====================================================

        c1, c2, c3 = st.columns([1, 1, 1])

        with c1:
            time_since_previous_BG_hours = st.slider(
                "Time since previous BG measurement (hours)",
                min_value=0.0,
                max_value=12.0,
                value=3.0,
                step=0.1,
                help=(
                    "Elapsed time between the immediately previous BG measurement "
                    "and the current/index BG measurement. For example, if the previous "
                    "BG was measured at 08:00 and the current BG was measured at 11:00, "
                    "enter 3.0."
                )
            )

        st.write("")

        button_cols = st.columns([1, 1, 1])

        with button_cols[1]:
            predict_button = st.form_submit_button(
                "Predict 🚀",
                use_container_width=True
            )

        # ====================================================
        # Prediction
        # ====================================================

        if predict_button:

            input_data = pd.DataFrame([{
                "BG": BG,
                "PBG": PBG,
                "MINBG": MINBG,
                "MAXBG": MAXBG,
                "CV": CV,
                "NHypo": NHypo,
                "NHyper": NHyper,
                "RAID": RAID,
                "Caloric": Caloric,
                "Age": Age,
                "hour_of_day": hour_of_day,
                "time_since_previous_BG_hours": time_since_previous_BG_hours
            }])

            input_data = input_data[FEATURES]

            with st.expander("Current input values", expanded=True):
                st.dataframe(input_data, hide_index=True, use_container_width=True)

            with st.spinner(text="Estimating risk..."):
                sleep(0.8)
                probability = model.predict_proba(input_data)[0, 1]

            st.write("---")
            st.markdown(
                '<div class="section-header">Prediction result</div>',
                unsafe_allow_html=True
            )

            st.metric(
                label="Predicted probability of next-measurement hypoglycemia",
                value=f"{probability * 100:.2f}%"
            )

            if probability >= THRESHOLD:
                st.markdown(
                    '<div class="result-high">Risk category: Higher predicted risk</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="result-low">Risk category: Lower predicted risk</div>',
                    unsafe_allow_html=True
                )

            st.markdown(
                f"""
                <p class="small-note">
                The risk category is based on an internally derived F2-oriented threshold of {THRESHOLD:.3f}.
                This threshold has not been externally validated.
                </p>
                """,
                unsafe_allow_html=True
            )

        else:
            with st.expander("Current input values", expanded=True):
                st.warning("No values have been submitted for prediction.")

    st.write("---")

    st.markdown(
        """
        <p class="small-note">
        This interface is a proof-of-concept research prototype. It should not be used to guide insulin adjustment,
        carbohydrate administration, or any other clinical decision.
        </p>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    run()