
import streamlit as st
import requests

API_URL = "https://startup-success-prediction-2.onrender.com"

st.set_page_config(
    page_title="Startup Success Prediction",
    page_icon="🚀",
    layout="centered"
)

st.title("🚀 Startup Success Prediction")
st.write("Predict whether a startup will be acquired or closed.")

st.divider()

st.subheader("Enter Startup Details")

with st.form("startup_form"):

    funding_total = st.number_input(
        "Total Funding (USD)",
        min_value=0.0,
        value=1000000.0
    )

    funding_rounds = st.number_input(
        "Funding Rounds",
        min_value=0,
        value=2
    )

    relationships = st.number_input(
        "Relationships",
        min_value=0,
        value=5
    )

    milestones = st.number_input(
        "Milestones",
        min_value=0,
        value=2
    )

    submit = st.form_submit_button(
        "Predict Startup Status",
        use_container_width=True
    )

if submit:

    startup_data = {
        "age_first_funding_year": 1.0,
        "age_last_funding_year": 3.0,
        "relationships": relationships,
        "funding_rounds": funding_rounds,
        "funding_total_usd": funding_total,
        "milestones": milestones,
        "avg_participants": 2.0,
        "is_top500": 1,
        "has_VC": 1,
        "has_angel": 0,
        "has_roundA": 1,
        "has_roundB": 0,
        "has_roundC": 0,
        "has_roundD": 0,
        "category_code": "software",
        "state_code": "CA"
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=startup_data,
            timeout=30
        )

        response.raise_for_status()
        result = response.json()

        st.subheader("Prediction Result")

        prediction = result["prediction"]

        if prediction == "acquired":
            st.success("🎉 Startup Status: ACQUIRED")
        elif prediction == "closed":
            st.warning("Startup Status: CLOSED")
        else:
            st.info(f"Predicted Status: {prediction}")

        st.write("Prediction Probabilities:")
        st.json(result["probabilities"])

    except requests.exceptions.ConnectionError:
        st.error("Please start FastAPI first.")

    except requests.exceptions.RequestException as error:
        st.error(f"API Error: {error}")


