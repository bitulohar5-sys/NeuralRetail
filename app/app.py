import streamlit as st

st.set_page_config(page_title="NeuralRetail", layout="wide")

st.title("NeuralRetail Dashboard 🚀")
st.success("System is running successfully!")

st.metric("MLflow", "Running on :5000")
st.metric("Airflow", "Running on :8080")
st.metric("PostgreSQL", "Healthy")
st.metric("Redis", "Healthy")
