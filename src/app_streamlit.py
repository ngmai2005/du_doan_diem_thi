import streamlit as st
import os, json
import numpy as np
import joblib

st.set_page_config(page_title="Dự đoán điểm thi", page_icon=" ", layout="centered")

st.title(" Dự đoán điểm thi dựa trên số giờ học")
st.write("Mô hình hồi quy tuyến tính/đa thức (scikit-learn).")

# Đường dẫn mô hình
default_model_path = "models/linear_regression.pkl"
model_path = st.text_input("Đường dẫn mô hình (.pkl)", default_model_path)

# Công tắc để xử lý mô hình cũ (0–100)
st.caption("Nếu bạn lỡ nạp mô hình cũ (train trên 0–100), bật công tắc dưới để đổi sang 0–10 khi hiển thị.")
model_trained_on_0_10 = st.toggle("Mô hình được train", value=True)

# Nút tải mô hình
if st.button("Tải mô hình"):
    if not os.path.exists(model_path):
        st.error(f"Không tìm thấy mô hình: {model_path}")
    else:
        try:
            st.session_state["model"] = joblib.load(model_path)
            st.success("Đã tải mô hình!")
        except Exception as e:
            st.error(f"Lỗi khi tải mô hình: {e}")

# Nhập giờ học
hours = st.number_input("Nhập số giờ học", min_value=0.0, max_value=24.0, value=3.0, step=0.5)

# Dự đoán
if "model" in st.session_state:
    try:
        X = np.array([[hours]], dtype=float)
        y_pred = float(st.session_state["model"].predict(X)[0])

        if not model_trained_on_0_10:
            y_pred = y_pred / 10.0

        st.metric("Điểm dự đoán", f"{y_pred:.2f}")
    except Exception as e:
        st.error(f"Lỗi khi dự đoán: {e}")
else:
    st.info("Hãy nhấn **Tải mô hình** trước.")
