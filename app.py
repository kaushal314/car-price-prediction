import streamlit as st
import pandas as pd
import joblib

st.title("🚗 Car Price Predictor")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("car_price_model.joblib")

data = load_model()
model = data["model"]
columns = data["columns"]
brands = data["brands"]

# Inputs
kms = st.number_input("Kilometres driven", min_value=0, value=40000, step=1000)
age = st.number_input("Car age (years)", min_value=0, value=5, step=1)
brand = st.selectbox("Car Brand", options=brands + ["other"])

# Prediction
if st.button("Predict"):
    row = pd.DataFrame([[kms, age, brand]], columns=["kms_driven", "car_age", "brand"])
    row = pd.get_dummies(row)
    row = row.reindex(columns=columns, fill_value=0)  # align with training cols
    price = model.predict(row)[0]
    st.success(f"Estimated Price: ₹ {price:,.0f}")
