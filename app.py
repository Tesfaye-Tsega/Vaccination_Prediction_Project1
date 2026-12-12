import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Child Vaccination Prediction",
    page_icon="💉",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load("final_best_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# ==========================================
# 3. APPLICATION TITLE
# ==========================================
st.title("💉 Child Vaccination Prediction System")

st.subheader("Prediction of Zero-Dose and Incomplete Vaccination Status")

st.markdown(
    """
    **Study area:** Rural Ethiopia

    This machine learning application predicts child vaccination
    status using selected maternal, child and household characteristics
    from the Ethiopian Demographic and Health Survey (EDHS).
    """
)

st.info(
    "Please provide the required information about the mother, "
    "child and household."
)

# ==========================================
# 4. INPUT FEATURES
# ==========================================

st.header("A. Maternal Characteristics")

col1, col2, col3 = st.columns(3)

with col1:
    mother_age = st.number_input(
        "Mother's age",
        min_value=15,
        max_value=49,
        value=25
    )

    mother_education = st.selectbox(
        "Mother's education",
        [0, 1, 2, 3],
        format_func=lambda x: {
            0: "No education",
            1: "Primary",
            2: "Secondary",
            3: "Higher"
        }[x]
    )

    mother_employment = st.selectbox(
        "Mother's employment",
        [0, 1],
        format_func=lambda x: {
            0: "No",
            1: "Yes"
        }[x]
    )

    marital_status = st.selectbox(
        "Marital status",
        [1, 2, 3]
    )

with col2:
    parity = st.selectbox(
        "Parity",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
         11, 12, 13, 14, 15, 17]
    )

    religion = st.selectbox(
        "Religion",
        [1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Orthodox",
            2: "Catholic",
            3: "Protestant",
            4: "Muslim",
            5: "Traditional"
        }[x]
    )

    literacy = st.selectbox(
        "Literacy",
        [0, 1, 2, 3, 4]
    )

    tetanus_injection = st.selectbox(
        "Tetanus injection",
        [0, 1, 2, 3, 4, 5, 6, 7, 8]
    )

with col3:
    partner_education = st.selectbox(
        "Partner's education",
        [0, 1, 2, 3, 8]
    )

    partner_occupation = st.selectbox(
        "Partner's occupation",
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    )

    maternal_PNC = st.selectbox(
        "Maternal postnatal care",
        [0, 1, 8]
    )

    ANC = st.selectbox(
        "Antenatal care (ANC)",
        [0, 1, 2, 3, 4, 5, 6, 7,
         8, 9, 10, 11, 12, 15]
    )

# ==========================================
# 5. CHILD CHARACTERISTICS
# ==========================================

st.header("B. Child Characteristics")

col1, col2, col3 = st.columns(3)

with col1:
    child_age_months = st.selectbox(
        "Child age category",
        [1, 2, 3],
        format_func=lambda x: {
            1: "0–11 months",
            2: "12–23 months",
            3: "24–59 months"
        }[x]
    )

    child_sex = st.selectbox(
        "Child sex",
        [1, 2],
        format_func=lambda x: {
            1: "Male",
            2: "Female"
        }[x]
    )

    birth_size = st.selectbox(
        "Size of child at birth",
        [1, 2, 3, 4, 5, 8]
    )

    multiple_birth_status = st.selectbox(
        "Multiple birth status",
        [0, 1, 2]
    )

with col2:
    birth_interval = st.number_input(
        "Birth interval (months)",
        min_value=7,
        max_value=246,
        value=24
    )

    breastfeeding_duration = st.selectbox(
        "Breastfeeding duration category",
        [93, 94, 95]
    )

    vitamin = st.selectbox(
        "Vitamin supplementation",
        [0, 1, 8]
    )

    ari_symptoms = st.selectbox(
        "ARI symptoms",
        [0, 2, 8]
    )

with col3:
    fever = st.selectbox(
        "Fever",
        [0, 1, 8]
    )

    diarrhea = st.selectbox(
        "Diarrhea",
        [0, 2, 8]
    )

    doctor_assisted = st.selectbox(
        "Doctor-assisted delivery",
        [0, 1]
    )

    place_of_delivery = st.selectbox(
        "Place of delivery",
        [2, 3]
    )

# ==========================================
# 6. HOUSEHOLD CHARACTERISTICS
# ==========================================

st.header("C. Household Characteristics")

col1, col2, col3 = st.columns(3)

with col1:
    wealth_index = st.selectbox(
        "Household wealth index",
        [1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Poorest",
            2: "Poorer",
            3: "Middle",
            4: "Richer",
            5: "Richest"
        }[x]
    )

    household_size = st.selectbox(
        "Household size",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
         11, 12, 13, 14, 15, 16, 17, 18, 24]
    )

with col2:
    region = st.selectbox(
        "Region",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
    )

    distance_to_HF_problem = st.selectbox(
        "Distance to health facility is a problem",
        [1, 2]
    )

with col3:
    media_exposure = st.selectbox(
        "Media exposure",
        [0, 1],
        format_func=lambda x: {
            0: "No",
            1: "Yes"
        }[x]
    )

    health_insurance = st.selectbox(
        "Health insurance",
        [0, 1],
        format_func=lambda x: {
            0: "No",
            1: "Yes"
        }[x]
    )

# ==========================================
# 7. COLLECT ALL MODEL INPUT FEATURES
# ==========================================

input_data = {
    "birth_interval": birth_interval,
    "mother_age": mother_age,
    "region": region,
    "ANC": ANC,
    "household_size": household_size,
    "parity": parity,
    "vitamin": vitamin,
    "wealth_index": wealth_index,
    "partner_occupation": partner_occupation,
    "birth_size": birth_size,
    "tetanus_injection": tetanus_injection,
    "child_age_months": child_age_months,
    "religion": religion,
    "partner_education": partner_education,
    "mother_education": mother_education,
    "literacy": literacy,
    "child_sex": child_sex,
    "breastfeeding_duration": breastfeeding_duration,
    "place_of_delivery": place_of_delivery,
    "distance_to_HF_problem": distance_to_HF_problem,
    "mother_employment": mother_employment,
    "media_exposure": media_exposure,
    "ari_symptoms": ari_symptoms,
    "fever": fever,
    "health_insurance": health_insurance,
    "diarrhea": diarrhea,
    "maternal_PNC": maternal_PNC,
    "doctor_assisted": doctor_assisted,
    "marital_status": marital_status,
    "multiple_birth_status": multiple_birth_status
}

input_df = pd.DataFrame([input_data])

# ==========================================
# 8. PREDICT VACCINATION STATUS
# ==========================================

st.divider()

st.header("D. Vaccination Status Prediction")

if st.button(
    "🔍 Predict Vaccination Status",
    type="primary",
    use_container_width=True
):

    try:

        # Check model input features
        if hasattr(model, "feature_names_in_"):

            expected_features = list(model.feature_names_in_)

            if set(expected_features) != set(input_df.columns):
                st.error(
                    "Input features do not match the model's "
                    "training features. Check preprocessing "
                    "and one-hot encoding."
                )
                st.write("Expected model features:", expected_features)
                st.write("Application features:", list(input_df.columns))
                st.stop()

            input_df = input_df[expected_features]

        # Predict class
        prediction = model.predict(input_df)[0]

        # Class labels
        class_labels = {
            0: "Zero-dose",
            1: "Incomplete Vaccination",
            2: "Fully Vaccinated"
        }

        predicted_label = class_labels.get(
            int(prediction),
            f"Unknown class: {prediction}"
        )

        # Display result
        st.success("Prediction completed successfully!")

        st.subheader("Predicted Vaccination Status")

        if prediction == 0:
            st.error("🔴 ZERO-DOSE CHILD")

        elif prediction == 1:
            st.warning("🟡 INCOMPLETE VACCINATION")

        elif prediction == 2:
            st.success("🟢 FULLY VACCINATED")

        st.write("Predicted class:", predicted_label)

        # Prediction probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Vaccination Status": [
                    class_labels.get(int(c), str(c))
                    for c in model.classes_
                ],
                "Probability (%)": probabilities * 100
            })

            st.subheader("Prediction Probability")

            st.bar_chart(
                probability_df.set_index("Vaccination Status")
            )

            st.dataframe(
                probability_df.style.format({
                    "Probability (%)": "{:.2f}%"
                }),
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction error: {e}")

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "MSc Research Project | Child Vaccination Prediction "
    "| Rural Ethiopia | EDHS Data"
)

st.caption(
    "Disclaimer: This application provides research-based "
    "predictions and is not a medical diagnosis or a replacement "
    "for professional vaccination assessment."
)
