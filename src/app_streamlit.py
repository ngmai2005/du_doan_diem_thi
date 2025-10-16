import streamlit as st
import os, json
import numpy as np
import joblib

st.set_page_config(page_title="Dự đoán điểm thi", page_icon="📚", layout="centered")

st.title("Dự đoán điểm thi dựa trên số giờ học")
st.write("Mô hình hồi quy tuyến tính/đa thức (scikit-learn).")

default_model_path = "models/linear_regression.pkl"
model_path = st.text_input("Đường dẫn mô hình (.pkl)", default_model_path)

if st.button("Tải mô hình"):
    if not os.path.exists(model_path):
        st.error(f"Không tìm thấy mô hình: {model_path}")
    else:
        st.session_state["model"] = joblib.load(model_path)
        st.success("Đã tải mô hình!")

hours = st.number_input("Nhập số giờ học", min_value=0.0, max_value=24.0, value=3.0, step=0.5)

if "model" in st.session_state:
    X = np.array([[hours]], dtype=float)
    y_pred = st.session_state["model"].predict(X)[0]
    st.metric("Điểm dự đoán", f"{y_pred:.2f}")
else:
    st.info("Hãy nhấn **Tải mô hình** trước.")
