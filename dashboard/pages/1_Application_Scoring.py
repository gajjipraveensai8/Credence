"""Interactive credit-risk scoring form."""
import os

import requests
import streamlit as st

st.title("Application scoring")
st.write("Enter the 19 financial/repayment attributes. Demographics are not accepted by the scoring API.")

api_url = os.getenv("CREDENCE_API_URL", "http://localhost:8000")
with st.form("application"):
    limit_bal = st.number_input("Credit limit (NT dollars)", min_value=0.0, value=50000.0)
    payments, bills, paid = {}, {}, {}
    c1, c2, c3 = st.columns(3)
    for month, col in zip((1, 2, 3, 4, 5, 6), [c1, c2, c3, c1, c2, c3]):
        payments[month] = col.number_input(f"Repayment status, month {month}", value=0.0, key=f"pay_{month}")
        bills[month] = col.number_input(f"Bill amount, month {month}", value=0.0, key=f"bill_{month}")
        paid[month] = col.number_input(f"Payment amount, month {month}", value=0.0, key=f"paid_{month}")
    submitted = st.form_submit_button("Estimate risk")

if submitted:
    payload = {"limit_bal": limit_bal, "pay_0": payments[1]}
    payload.update({f"pay_{month}": payments[month] for month in range(2, 7)})
    payload.update({f"bill_amt{month}": bills[month] for month in range(1, 7)})
    payload.update({f"pay_amt{month}": paid[month] for month in range(1, 7)})
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.metric("Estimated default probability", f"{result['default_probability']:.1%}")
        st.write(f"Risk band: **{result['risk_band']}** · Model decision: **{'elevated risk' if result['predicted_default'] else 'lower risk'}**")
        st.caption("An estimate only; use validated policies and human review before decisions.")
    except requests.RequestException as exc:
        st.error(f"Prediction service unavailable: {exc}")
