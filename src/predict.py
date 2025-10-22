import argparse
import joblib
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Dự đoán điểm thi từ số giờ học )")
    parser.add_argument("--model", type=str, default="models/linear_regression.pkl")
    parser.add_argument("--hours", type=float, required=True, help="Số giờ học (float)")
    args = parser.parse_args()

    model = joblib.load(args.model)
    X = np.array([[args.hours]], dtype=float)
    y_pred = model.predict(X)[0]  # đã ở thang 0–10 vì model được train theo cách A
    print(f"Số giờ học: {args.hours:.2f} -> Dự đoán điểm: {y_pred:.2f}")

if __name__ == "__main__":
    main()
