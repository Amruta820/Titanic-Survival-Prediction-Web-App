
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("titanic_model.joblib")

model_data = load_model()
model = model_data['model']
features = model_data['features']

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# App heading
st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict the likelihood of survival.")

st.divider()

# User inputs
st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Gender", ["male", "female"])
    age = st.slider("Age", 1, 80, 25)
    sibsp = st.slider("Number of Siblings/Spouses", 0, 8, 0)

with col2:
    parch = st.slider("Number of Parents/Children", 0, 6, 0)
    fare = st.slider("Ticket Fare (£)", 0.0, 500.0, 32.0)
    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"],
        format_func=lambda x: {
            "S": "Southampton",
            "C": "Cherbourg",
            "Q": "Queenstown"
        }[x]
    )

# Prepare input data
input_data = pd.DataFrame([{
    'pclass': pclass,
    'age': age,
    'sibsp': sibsp,
    'parch': parch,
    'fare': fare,
    'sex_male': int(sex == "male"),
    'embarked_Q': int(embarked == "Q"),
    'embarked_S': int(embarked == "S")
}])

# Match training feature order
input_data = input_data.reindex(columns=features, fill_value=0)

st.divider()

# Prediction button
if st.button("Predict Survival", type="primary", use_container_width=True):
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    survival_probability = probabilities[list(model.classes_).index(1)]

    if prediction == 1:
        st.success("🎉 Prediction: Passenger is likely to survive!")
    else:
        st.error("Prediction: Passenger is unlikely to survive.")

    st.metric(
        "Estimated Survival Probability",
        f"{survival_probability * 100:.2f}%"
    )

    st.progress(float(survival_probability))

    st.caption("This is a machine learning prediction, not a guarantee.")
