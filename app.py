import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load("models/house_price_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp{
    background:#f5f7fb;
}

.main-header{
    background:white;
    padding:25px;
    border-radius:18px;
    box-shadow:0 2px 15px rgba(0,0,0,0.08);
    margin-bottom:20px;
}

.big-title{
    font-size:48px;
    font-weight:800;
    color:#1e293b;
}

.sub-title{
    color:#64748b;
    font-size:18px;
}

.section-box{
    background:white;
    padding:20px;
    border-radius:18px;
    box-shadow:0 2px 12px rgba(0,0,0,0.08);
    margin-bottom:20px;
}

.result-box{
    background:linear-gradient(135deg,#2563eb,#1d4ed8);
    color:white;
    padding:30px;
    border-radius:18px;
    text-align:center;
    margin-top:20px;
}

.metric{
    font-size:42px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

col1,col2 = st.columns([5,1])

with col1:

    st.markdown("""
    <div class="main-header">
        <div class="big-title">
            🏠 House Price Prediction Portal
        </div>
        <div class="sub-title">
            AI Powered Real Estate Value Estimator
        </div>
    </div>
    """,unsafe_allow_html=True)

with col2:
    st.success("🟢 Model Ready")

# ---------------- PROPERTY DETAILS ----------------

st.markdown("## 🏡 Property Details")

c1,c2,c3 = st.columns(3)

with c1:
    bedrooms = st.number_input(
        "Bedrooms",
        1,20,3
    )

    floors = st.number_input(
        "Floors",
        1.0,5.0,1.0
    )

with c2:
    bathrooms = st.number_input(
        "Bathrooms",
        1.0,10.0,2.0
    )

    waterfront = st.selectbox(
        "Waterfront",
        [0,1]
    )

with c3:
    view = st.slider(
        "View",
        0,4,0
    )

    condition = st.slider(
        "Condition",
        1,5,3
    )

# ---------------- AREA DETAILS ----------------

st.markdown("## 📐 Area Information")

c1,c2 = st.columns(2)

with c1:

    sqft_living = st.number_input(
        "Sqft Living",
        value=1500
    )

    sqft_above = st.number_input(
        "Sqft Above",
        value=1200
    )

    sqft_living15 = st.number_input(
        "Sqft Living15",
        value=1500
    )

with c2:

    sqft_lot = st.number_input(
        "Sqft Lot",
        value=5000
    )

    sqft_basement = st.number_input(
        "Sqft Basement",
        value=0
    )

    sqft_lot15 = st.number_input(
        "Sqft Lot15",
        value=5000
    )

# ---------------- QUALITY DETAILS ----------------

st.markdown("## ⭐ House Quality")

grade = st.slider(
    "Grade",
    1,13,7
)

# ---------------- CONSTRUCTION ----------------

st.markdown("## 🏗 Construction Information")

c1,c2 = st.columns(2)

with c1:
    yr_built = st.number_input(
        "Year Built",
        1900,2025,2000
    )

with c2:
    yr_renovated = st.number_input(
        "Year Renovated",
        0,2025,0
    )

# ---------------- LOCATION ----------------

st.markdown("## 📍 Location Information")

c1,c2,c3 = st.columns(3)

with c1:
    zipcode = st.number_input(
        "Zipcode",
        value=98001
    )

with c2:
    lat = st.number_input(
        "Latitude",
        value=47.50,
        format="%.5f"
    )

with c3:
    long = st.number_input(
        "Longitude",
        value=-122.20,
        format="%.5f"
    )

# ---------------- SALE INFO ----------------

st.markdown("## 📅 Sale Information")

c1,c2,c3 = st.columns(3)

with c1:
    year = st.number_input(
        "Sale Year",
        2014,2030,2015
    )

with c2:
    month = st.number_input(
        "Month",
        1,12,6
    )

with c3:
    day = st.number_input(
        "Day",
        1,31,15
    )

st.write("")
st.write("")

# ---------------- PREDICTION ----------------

if st.button(
    "💰 Predict House Price",
    use_container_width=True
):

    features = np.array([[
        bedrooms,
        bathrooms,
        sqft_living,
        sqft_lot,
        floors,
        waterfront,
        view,
        condition,
        grade,
        sqft_above,
        sqft_basement,
        yr_built,
        yr_renovated,
        zipcode,
        lat,
        long,
        sqft_living15,
        sqft_lot15,
        year,
        month,
        day
    ]])

    features_scaled = scaler.transform(features)

    prediction = model.predict(
        features_scaled
    )[0]

    st.markdown(
        f"""
        <div class="result-box">
            <h2>Predicted House Price</h2>
            <div class="metric">
                ${prediction:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )