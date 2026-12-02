import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

st.set_page_config(page_title="AI Bank Underwriting Engine", page_icon="🏦", layout="centered")
st.title("🏦 Smart Credit Risk & Underwriting System")
st.caption("Hybrid Policy Rules + Fairness-Blind ML Engine (5:1 Asymmetric Cost Optimized)")

# Load the saved production pipeline
model = joblib.load("german_credit_production_model.joblib")

# --- 1. APPLICANT INPUT FORM ---
st.subheader("1. Applicant Financial Profile")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Applicant Age (Years)", min_value=18, max_value=80, value=32)
    checking = st.selectbox("Checking Account Status", ["< 0 DM", "0 - 200 DM", ">= 200 DM", "No checking"])
    savings = st.selectbox("Savings Account", ["No savings", "< 100 DM", "100 - 500 DM", "500 - 1000 DM", ">= 1000 DM"])
    employment = st.selectbox("Employment Tenure", ["Unemployed", "< 1 year", "1 - 4 years", "4 - 7 years", ">= 7 years"])

with col2:
    credit_amount = st.number_input("Requested Loan Amount (DM)", min_value=250, max_value=20000, value=3500, step=250)
    duration = st.slider("Loan Tenure (Months)", min_value=6, max_value=72, value=24)
    installment_rate = st.selectbox("Installment Burden (% of Disposable Income Tier)", [1, 2, 3, 4], index=1)
    credit_history = st.selectbox("Credit History", [
        "Existing credits paid duly", "Critical/other credits existing",
        "Delay in paying off", "All credits at bank paid duly", "No credits / paid duly"
    ])

# --- 2. RUN UNDERWRITING ENGINE ---
if st.button("Evaluate Loan Application", type="primary"):
    reasons = []
    
    # Layer 1: Hard Bank Policy Rules (Knockout Checks)
    if age < 21 or age > 65:
        reasons.append("Policy Knockout: Age outside 21–65 retail lending window.")
    if installment_rate >= 4 and checking == "< 0 DM":
        reasons.append("Policy Knockout: High EMI burden (Tier 4) with overdrawn checking balance.")
    if employment == "Unemployed" and credit_amount > 5000:
        reasons.append("Policy Knockout: Unsecured loan > 5,000 DM not permitted while unemployed.")

    # Prepare feature row matching training schema (with default baseline values for remaining fields)
    input_df = pd.DataFrame([{
        'Checking_Status': checking, 'Credit_History': credit_history, 'Purpose': 'Radio/television',
        'Savings_Account': savings, 'Employment_Since': employment, 'Installment_Rate': installment_rate,
        'Other_Debtors': 'None', 'Residence_Since': 2, 'Property': 'Real estate', 'Age_Years': age,
        'Other_Installments': 'None', 'Housing': 'Own', 'Existing_Credits': 1,
        'Job': 'Skilled employee/official', 'Dependents': 1, 'Telephone': 'Yes',
        'Log_Credit_Amount': np.log1p(credit_amount), 'Log_Duration': np.log1p(duration)
    }])

    # Layer 2: ML Default Probability
    default_prob = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("2. Underwriting Decision & Audit Record")

    if reasons:
        st.error("❌ DECISION: AUTO-REJECT (Bank Policy Rule Violation)")
        for r in reasons:
            st.write(f"- {r}")
    elif default_prob < 0.25:
        st.success(f"✅ DECISION: AUTO-APPROVE (Default Risk: {default_prob:.1%})")
        st.info(f"**Key Fact Statement (KFS) Summary:** Approved Amount: {credit_amount} DM | Tenure: {duration} Months | Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    elif default_prob < 0.55:
        st.warning(f"⚠️ DECISION: MANUAL UNDERWRITER REVIEW (Borderline Risk: {default_prob:.1%})")
        st.write("- Routed to human credit officer for bank statement and income verification.")
    else:
        st.error(f"❌ DECISION: AUTO-REJECT (High ML Default Risk: {default_prob:.1%})")
        st.write("- **Adverse Action Notice:** Estimated default probability exceeds the bank's 5:1 loss threshold.")
