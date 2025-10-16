import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data(path):
    df = pd.read_csv(path)
    if not {"hours", "score"}.issubset(df.columns):
        raise ValueError("CSV phải có 2 cột: 'hours', 'score'")
    X = df[["hours"]].values
    y = df["score"].values
    return X, y

def build_model(poly_degree=1):
    if poly_degree <= 1:
        model = Pipeline([
            ("reg", LinearRegression())
        ])
    else:
        model = Pipeline([
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
            ("reg", LinearRegression())
        ])
    return model

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình dự đoán điểm thi từ giờ học")
    parser.add_argument("--data", type=str, default="data/study_hours.csv")
    parser.add_argument("--model", type=str, default="models/linear_regression.pkl")
    parser.add_argument("--poly", type=int, default=1, help="Bậc đa thức (1 = tuyến tính)")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    model = build_model(poly_degree=args.poly)
    model.fit(X_train, y_train)

    # Đánh giá
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    try:
        rmse = mean_squared_error(y_test, y_pred, squared=False)  # sklearn mới
    except TypeError:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))        # fallback sklearn cũ
    r2 = r2_score(y_test, y_pred)

    # Lưu mô hình
    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    joblib.dump(model, args.model)

    metrics = {
        "poly_degree": args.poly,
        "test_size": args.test_size,
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    with open(os.path.join(os.path.dirname(args.model), "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("Đã train xong!")
    print("Lưu mô hình vào:", args.model)
    print("Metrics:", json.dumps(metrics, ensure_ascii=False))

if __name__ == "__main__":
    main()
