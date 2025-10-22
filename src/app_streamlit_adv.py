import os, io, json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib

from train_adv import load_csv, build_pipeline, compute_prediction_bands

st.set_page_config(page_title="Dự đoán điểm thi", page_icon=" ", layout="centered")
st.title("Dự đoán điểm thi dựa trên số giờ học")

with st.expander("Cấu hình huấn luyện", expanded=True):
    col1, col2 = st.columns(2)
    model_type = col1.selectbox("Thuật toán", ["poly", "linear", "ridge", "lasso", "huber", "ransac"], index=0)
    degree = col2.slider("Bậc đa thức (nếu poly/ridge/lasso)", 1, 5, 2)
    alpha = col1.number_input("alpha (ridge/lasso)", min_value=0.0, value=1.0, step=0.1)
    test_size = col2.slider("Tỷ lệ test", 0.1, 0.4, 0.2, step=0.05)
    kfold = col1.slider("KFold CV", 3, 10, 5)
    model_path = st.text_input("Lưu mô hình ra", "models/adv_model.pkl")

with st.expander("Chọn dữ liệu", expanded=True):
    opt = st.radio("Nguồn dữ liệu", ["CSV nội bộ (data/study_hours.csv)", "Tải CSV (upload)"], horizontal=True)
    uploaded = None
    if opt == "Tải CSV (upload)":
        uploaded = st.file_uploader("Chọn file CSV (cột: hours, score hoặc scores)", type=["csv"])

train_btn = st.button("Huấn luyện")

if train_btn:
    try:
        # 1) Nạp dữ liệu
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            df.columns = [c.strip().lower() for c in df.columns]
            if "score" not in df.columns and "scores" not in df.columns:
                st.error("CSV cần có cột 'score' hoặc 'scores'"); st.stop()
            if "score" not in df.columns and "scores" in df.columns:
                df = df.rename(columns={"scores": "score"})
        else:
            df = load_csv("data/study_hours.csv")  # trả về cột 'hours' & 'score'

        df["score"] = df["score"] / 10.0

        X = df[["hours"]].values.astype(float)
        y = df["score"].values.astype(float)  # giờ là thang 0–10

        # 2) Xây & train pipeline
        pipe = build_pipeline(model_type, degree, alpha)
        from sklearn.model_selection import train_test_split, KFold, cross_val_score
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)

        # 3) Đánh giá 
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        mae = mean_absolute_error(y_te, y_pred)
        try:
            rmse = mean_squared_error(y_te, y_pred, squared=False)
        except TypeError:
            rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2  = r2_score(y_te, y_pred)

        # 4) Cross-validation
        kf = KFold(n_splits=kfold, shuffle=True, random_state=42)
        cv_mae = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error").mean()
        try:
            cv_rmse = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error").mean()
        except ValueError:
            mse = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_squared_error").mean()
            cv_rmse = np.sqrt(mse)
        cv_r2 =  cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()

        # 5) Lưu mô hình
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pipe, model_path)

        st.success("Đã huấn luyện xong & lưu mô hình!")
        st.json({
            "scale": "0-10",
            "model_type": model_type, "degree": degree, "alpha": alpha,
            "test_mae": round(float(mae),4), "test_rmse": round(float(rmse),4), "test_r2": round(float(r2),4),
            "cv_mae": round(float(cv_mae),4), "cv_rmse": round(float(cv_rmse),4), "cv_r2": round(float(cv_r2),4),
        })

        # 6) Biểu đồ
        fig = plt.figure()
        plt.scatter(X, y, alpha=0.6, label="Data")
        grid = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
        y_fit = pipe.predict(grid)
        plt.plot(grid.flatten(), y_fit, label="Fit", linewidth=2)
        if model_type in {"linear","poly","ridge","lasso"}:
            bands = compute_prediction_bands(pipe, X_tr, y_tr, grid, conf=0.95)
            if bands:
                order = np.argsort(grid.flatten())
                g = grid.flatten()[order]
                plt.fill_between(g, bands["pi_low"][order], bands["pi_high"][order], alpha=0.2, label="95% PI")
        plt.xlabel("Hours"); plt.ylabel("Score (0–10)"); plt.legend()
        st.pyplot(fig)

        st.session_state["model_path"] = model_path

    except Exception as e:
        st.error(f"Lỗi: {e}")

st.markdown("---")
st.subheader("Dự đoán")
mp = st.text_input("Đường dẫn mô hình (.pkl)", st.session_state.get("model_path","models/adv_model.pkl"))
h = st.number_input("Nhập số giờ học", min_value=0.0, max_value=24.0, value=3.0, step=0.5)
if st.button("Dự đoán"):
    if not os.path.exists(mp):
        st.error("Chưa có mô hình. Huấn luyện trước hoặc chọn đúng đường dẫn.")
    else:
        m = joblib.load(mp)
        Xnew = np.array([[h]], dtype=float)
        yhat = float(m.predict(Xnew)[0])  # model đã học ở thang 0–10
        st.metric("Điểm dự đoán", f"{yhat:.2f}")
