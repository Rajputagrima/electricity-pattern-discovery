import sys
import os
# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
from api_client import generate_data, run_detection, get_alerts, get_metrics

st.set_page_config(page_title="Electricity Pattern Discovery", layout="wide")
st.title("⚡ Smart Grid Load Balancing - Unsupervised Consumption Pattern Mining")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Generate Data", "Detection", "Alerts", "Evaluation"])

if page == "Generate Data":
    st.header("Generate Synthetic Electricity Consumption Data")
    if st.button("Generate New Data"):
        with st.spinner("Generating..."):
            res = generate_data()
            if res and res.status_code == 200:
                st.success("Data generation started. Refresh after 10 seconds.")
            else:
                st.error("Backend not running? Start it first.")

elif page == "Detection":
    st.header("Run Anomaly Detection")
    if st.button("Run Detection"):
        with st.spinner("Running ML pipeline..."):
            res = run_detection()
            if res and res.status_code == 200:
                st.success("Detection complete. Check Alerts.")
            else:
                st.error("Detection failed. Check backend.")

elif page == "Alerts":
    st.header("Suspicious Households")
    alerts = get_alerts()
    if alerts:
        st.dataframe(pd.DataFrame(alerts))
        for a in alerts:
            st.warning(f"🏠 {a['household']} - Score: {a['anomaly_score']:.2f} - {a['motif_explanation']}")
    else:
        st.info("No alerts. Run detection first.")

elif page == "Evaluation":
    st.header("Performance Metrics")
    metrics = get_metrics()
    if "error" not in metrics:
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision", metrics['precision'])
        col2.metric("Recall", metrics['recall'])
        col3.metric("F1 Score", metrics['f1'])
    else:
        st.error(metrics['error'])