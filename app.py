import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Load model and column structure ──────────────────────────────────────────
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('columns.pkl', 'rb') as f:
    model_columns = pickle.load(f)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")
st.title("🏦 Loan Approval Prediction")
st.markdown("Fill in the applicant details below to predict loan approval.")
st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=28)
    
    income = st.number_input("Annual Income (₹)", min_value=0,   max_value=10000000, value=60000, step=1000)
    
    emp_exp = st.number_input("Employment Experience (years)", min_value=0, max_value=50, value=3)
    
    loan_amnt = st.number_input("Loan Amount (₹)",   min_value=500, max_value=35000, value=10000, step=500)
    
    loan_int = st.slider("Interest Rate (%)", min_value=5.0, max_value=20.0, value=11.0, step=0.1)

with col2:
    credit_score = st.number_input("Credit Score", min_value=390, max_value=850, value=650)
    
    cred_hist    = st.number_input("Credit History Length (years)", min_value=0, max_value=30, value=4)
    gender = st.selectbox("Gender", ["male", "female"])
    
    education = st.selectbox("Education", ["High School", "Associate", "Bachelor", "Master", "Doctorate"])
    
    home = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    
    intent = st.selectbox("Loan Intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
    
    default = st.selectbox("Previous Loan Default?", ["No", "Yes"])

st.divider()

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔍 Predict", use_container_width=True, type="primary"):

    # Compute derived feature
    loan_percent_income = np.sqrt(loan_amnt / income) if income > 0 else 0

    # Apply same transformations as training
    age_t        = np.log1p(age)
    income_t     = np.log1p(income)
    emp_exp_t    = np.log1p(emp_exp)
    loan_amnt_t  = np.sqrt(loan_amnt)
    cred_hist_t  = np.sqrt(cred_hist)

    # Encode ordinal features
    edu_map  = {"High School":0, "Associate":1, "Bachelor":2, "Master":3, "Doctorate":4}
    def_map  = {"No":0, "Yes":1}

    # Build base input dict
    input_dict = {
        "person_age":                    age_t,
        "person_income":                 income_t,
        "person_emp_exp":                emp_exp_t,
        "loan_amnt":                     loan_amnt_t,
        "loan_int_rate":                 loan_int,
        "loan_percent_income":           loan_percent_income,
        "cb_person_cred_hist_length":    cred_hist_t,
        "credit_score":                  credit_score,
        "person_education":              edu_map[education],
        "previous_loan_defaults_on_file": def_map[default],
    }

    # One-hot columns — set all to 0 first
    for col in model_columns:
        if col not in input_dict:
            input_dict[col] = 0

    # Set correct one-hot flags
    if f"person_gender_{gender}" in input_dict:
        input_dict[f"person_gender_{gender}"] = 1
    if f"person_home_ownership_{home}" in input_dict:
        input_dict[f"person_home_ownership_{home}"] = 1
    if f"loan_intent_{intent}" in input_dict:
        input_dict[f"loan_intent_{intent}"] = 1

    # Build DataFrame in exact column order model was trained on
    input_df = pd.DataFrame([input_dict])[model_columns]

    # Predict
    prediction    = model.predict(input_df)[0]
    probability   = model.predict_proba(input_df)[0]

    # ── Display result ────────────────────────────────────────────────────────
    if prediction == 1:
        st.success(f"✅ Loan APPROVED  —  Confidence: {probability[1]*100:.1f}%")
    else:
        st.error(f"❌ Loan REJECTED  —  Confidence: {probability[0]*100:.1f}%")

    # Show probability bar
    st.markdown("**Approval Probability**")
    st.progress(float(probability[1]))

    # Show input summary
    with st.expander("View processed input"):
        st.dataframe(input_df.T.rename(columns={0:"Value"}))