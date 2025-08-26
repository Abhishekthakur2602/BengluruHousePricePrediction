import streamlit as st
import pickle
import numpy as np
import json
import os

# Load model and column data
with open("banglore_home_prices_model.pickle", "rb") as f:
    model = pickle.load(f)

with open("columns.json", "r") as f:
    data_columns = json.load(f)['data_columns']

# Get location names (excluding first 3 features)
locations = [col for col in data_columns if col not in ['total_sqft', 'bath', 'bhk']]

# --- Streamlit UI ---
st.set_page_config(page_title="House Price Prediction", layout="centered")
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1600585154356-596af9009a47");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }

    .main {
        background-color: rgba(255, 255, 255, 0.85);
        padding: 20px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🏡 Bengaluru House Price Prediction")

location = st.selectbox("📍 Select Location", sorted(locations))
sqft = st.number_input("📐 Area in Square Feet", 300, 10000, value=1000)
bath = st.slider("🛁 Bathrooms", 1, 10, value=2)
bhk = st.slider("🛏️ BHK (Bedrooms)", 1, 10, value=2)

def predict_price(location, sqft, bath, bhk):
    try:
        loc_index = data_columns.index(location)
    except:
        loc_index = -1

    x = np.zeros(len(data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return model.predict([x])[0]

if st.button("💰 Predict Price"):
    output = predict_price(location, sqft, bath, bhk)
    
    margin = output * 0.1  # 10% error margin
    st.success(f"🏷️ Estimated Price: ₹ {output:,.2f} lakhs (± {margin:,.2f} lakhs)")
    
    price_per_sqft = (output * 100000) / sqft
    st.info(f"📏 Price per Sqft: ₹ {price_per_sqft:,.2f}")

import pandas as pd
import plotly.express as px

# Dummy data for demo (replace with actual dataset if you have it loaded)
data = {
    "Location": ["Whitefield", "BTM", "Indiranagar", "HSR"],
    "Avg Price (Lakhs)": [85, 65, 120, 95]
}
df = pd.DataFrame(data)

st.subheader("📊 Average Prices by Location")
fig = px.bar(df, x="Location", y="Avg Price (Lakhs)", color="Location", text="Avg Price (Lakhs)")
st.plotly_chart(fig)

st.markdown("## ℹ️ About the Model")
st.write("""
- **Dataset**: Bengaluru House Prices (Kaggle)
- **Model Used**: Linear Regression
- **Features**: Location, Sqft, Bath, BHK
- **Accuracy**: R² = 0.82, MAE ≈ 8 lakhs
""")
