"""
Customer Churn Prediction - Streamlit App

Run:
    python -m streamlit run app.py
"""

import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ChurnAI - Customer Churn Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SIMPLE CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }

    .main-title {
        font-size: 48px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #aab2c0;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 26px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    .small-text {
        color: #9aa4b5;
        font-size: 14px;
    }

    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        background-color: #171b25;
        border: 1px solid #303746;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .result-number {
        font-size: 42px;
        font-weight: 800;
    }

    .footer {
        text-align: center;
        color: #687386;
        margin-top: 50px;
        padding: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    churn_classes = joblib.load("churn_classes.pkl")

    return model, encoders, feature_columns, churn_classes


try:
    model, encoders, feature_columns, churn_classes = load_artifacts()

except Exception as e:
    st.error("❌ Could not load the model files.")
    st.warning(
        "Make sure model.pkl, encoders.pkl, feature_columns.pkl and "
        "churn_classes.pkl are in the same folder as app.py."
    )
    st.exception(e)
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("# 🤖 ChurnAI")

    st.caption("Customer Churn Intelligence")

    st.divider()

    st.markdown("### 📊 Model Information")

    st.metric(
        "Algorithm",
        "Random Forest"
    )

    st.metric(
        "Input Features",
        len(feature_columns)
    )

    st.metric(
        "Prediction",
        "Real-Time"
    )

    st.divider()

    st.markdown("### 💡 How it works")

    st.write(
        "Enter customer information → "
        "the Random Forest model analyzes the data → "
        "the system predicts whether the customer is likely to churn."
    )

    st.divider()

    st.caption("Machine Learning Customer Analytics")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 Customer Churn Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict customer churn using your trained Random Forest model'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# TOP INFORMATION CARDS
# ============================================================

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.metric(
        "🤖 Model",
        "Random Forest"
    )

with info2:
    st.metric(
        "📊 Features",
        len(feature_columns)
    )

with info3:
    st.metric(
        "⚡ Mode",
        "Real-Time"
    )

with info4:
    st.metric(
        "🎯 Task",
        "Churn Prediction"
    )


st.divider()


# ============================================================
# CUSTOMER INPUT
# ============================================================

st.markdown(
    '<div class="section-title">👤 Enter Customer Details</div>',
    unsafe_allow_html=True
)

st.caption(
    "Provide the customer's information below and click Predict Churn."
)


inputs = {}

col1, col2 = st.columns(2)

fields = list(feature_columns)

half = len(fields) // 2


# ============================================================
# INPUT FIELD FUNCTION
# ============================================================

def render_field(column_name, target):

    if column_name in encoders:

        options = list(encoders[column_name].classes_)

        target[column_name] = st.selectbox(
            column_name,
            options,
            key=f"input_{column_name}"
        )

    elif column_name == "SeniorCitizen":

        target[column_name] = st.selectbox(
            column_name,
            [0, 1],
            key=f"input_{column_name}"
        )

    elif column_name == "tenure":

        target[column_name] = st.number_input(
            column_name,
            min_value=0,
            max_value=100,
            value=12,
            step=1,
            key=f"input_{column_name}"
        )

    else:

        target[column_name] = st.number_input(
            column_name,
            min_value=0.0,
            value=50.0,
            step=1.0,
            key=f"input_{column_name}"
        )


# ============================================================
# RENDER INPUTS
# ============================================================

with col1:

    for field in fields[:half]:
        render_field(field, inputs)


with col2:

    for field in fields[half:]:
        render_field(field, inputs)


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.write("")

button_col1, button_col2, button_col3 = st.columns(
    [1, 2, 1]
)

with button_col2:

    predict_clicked = st.button(
        "🚀  PREDICT CUSTOMER CHURN",
        use_container_width=True,
        type="primary"
    )


# ============================================================
# PREDICTION
# ============================================================

if predict_clicked:

    with st.spinner("🧠 Analyzing customer profile..."):

        # -----------------------------------------------
        # Prepare input
        # -----------------------------------------------

        row = {}

        for column_name in feature_columns:

            value = inputs[column_name]

            if column_name in encoders:

                value = encoders[column_name].transform(
                    [str(value)]
                )[0]

            row[column_name] = value

        X_new = pd.DataFrame(
            [row]
        )[feature_columns]

        # -----------------------------------------------
        # Prediction
        # -----------------------------------------------

        prediction = model.predict(X_new)[0]

        probabilities = model.predict_proba(X_new)[0]

        label = churn_classes[prediction]

        probability = probabilities[prediction]

    # ====================================================
    # RESULT
    # ====================================================

    st.divider()

    st.markdown(
        '<div class="section-title">🎯 Prediction Result</div>',
        unsafe_allow_html=True
    )

    if label == "Yes":

        st.error(
            "⚠️ HIGH CHURN RISK — Customer is likely to churn."
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-number">
                    ⚠️ {probability:.1%}
                </div>
                <p>Estimated Churn Probability</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.warning(
            "💡 Business Insight: Consider targeted retention "
            "offers, customer support, or engagement campaigns."
        )

    else:

        st.success(
            "🎉 LOW CHURN RISK — Customer is likely to stay."
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-number">
                    💚 {probability:.1%}
                </div>
                <p>Model Confidence for This Prediction</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "💡 Business Insight: Continue maintaining good "
            "service quality and customer engagement."
        )

        # Small animation
        st.balloons()


    # ====================================================
    # PROBABILITY GRAPH
    # ====================================================

    st.markdown(
        '<div class="section-title">📈 Prediction Probability</div>',
        unsafe_allow_html=True
    )

    probability_data = pd.DataFrame(
        {
            "Prediction": [
                str(c)
                for c in churn_classes
            ],
            "Probability": probabilities
        }
    )

    st.bar_chart(
        probability_data.set_index("Prediction"),
        y="Probability",
        height=300
    )


    # ====================================================
    # MODEL METRICS
    # ====================================================

    st.markdown(
        '<div class="section-title">📊 Prediction Summary</div>',
        unsafe_allow_html=True
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Prediction",
            str(label)
        )

    with metric2:

        st.metric(
            "Probability",
            f"{probability:.2%}"
        )

    with metric3:

        confidence = max(probabilities)

        st.metric(
            "Model Confidence",
            f"{confidence:.2%}"
        )


    # ====================================================
    # CUSTOMER DATA SUMMARY
    # ====================================================

    with st.expander("🔎 View Processed Customer Data"):

        st.dataframe(
            X_new,
            use_container_width=True
        )


    # ====================================================
    # LOGGING
    # ====================================================

    os.makedirs("logs", exist_ok=True)

    with open(
        "logs/predictions.log",
        "a",
        encoding="utf-8"
    ) as log_file:

        log_file.write(
            f"{datetime.now().isoformat()} | "
            f"streamlit | "
            f"input={row} | "
            f"prediction={label} | "
            f"proba={probabilities.tolist()}\n"
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        🤖 ChurnAI • Customer Churn Prediction System
        <br><br>
        Powered by Random Forest Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)