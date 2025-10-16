import argparse, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import (
    LinearRegression,   # Hồi quy tuyến tính OLS: tối thiểu tổng bình phương sai số
    Ridge,              # Regularization L2: thêm phạt ||w||_2^2 để giảm overfit
    Lasso,              # Regularization L1: thêm phạt ||w||_1 giúp "chọn đặc trưng" (nhiều w = 0)
    HuberRegressor,     # Robust: ít bị outlier kéo lệch, loss "lai" giữa L2 và L1
    RANSACRegressor     # Robust mạnh: lặp ngẫu nhiên, fit trên inliers, bỏ qua outliers
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import scipy.stats as stats
import joblib

def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "hours" not in df.columns: raise ValueError("Thiếu cột 'hours'")
    target = "score" if "score" in df.columns else ("scores" if "scores" in df.columns else None)
    if target is None: raise ValueError("Thiếu cột 'score' hoặc 'scores'")
    return df[["hours", target]].rename(columns={target: "score"})

def build_pipeline(model_type: str = "poly", degree: int = 2, alpha: float = 1.0) -> Pipeline:
    """
    Trả về Pipeline sklearn tương ứng:
      - linear  : chỉ LinearRegression (OLS) trên đặc trưng gốc h
      - poly    : PolynomialFeatures(h^2, h^3,...) + chuẩn hóa + LinearRegression
      - ridge   : (tuỳ degree) + chuẩn hóa + Ridge(alpha)  (L2)
      - lasso   : (tuỳ degree) + chuẩn hóa + Lasso(alpha)  (L1)
      - huber   : chuẩn hóa + Huber (robust với outlier)
      - ransac  : chuẩn hóa + RANSAC(LinearRegression) (robust mạnh)
    """
    mt = model_type.lower()
    if mt == "linear":
        return Pipeline([("reg", LinearRegression())])
    if mt == "poly":
        return Pipeline([("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                         ("scaler", StandardScaler()),
                         ("reg", LinearRegression())])
    if mt == "ridge":
        steps = []
        if degree > 1: steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
        steps += [("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha, random_state=42))]
        return Pipeline(steps)
    if mt == "lasso":
        steps = []
        if degree > 1: steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
        steps += [("scaler", StandardScaler()), ("reg", Lasso(alpha=alpha, max_iter=10000, random_state=42))]
        return Pipeline(steps)
    if mt == "huber":
        return Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor())])
    if mt == "ransac":
        return Pipeline([("scaler", StandardScaler()), ("reg", RANSACRegressor(base_estimator=LinearRegression(), random_state=42))])
    raise ValueError("model_type không hợp lệ")

def plot_residuals(y_true, y_pred, out_hist, out_qq):
    residuals = y_true - y_pred
    plt.figure(); plt.hist(residuals, bins=12); plt.title("Residuals histogram"); plt.xlabel("Residual"); plt.ylabel("Count")
    plt.savefig(out_hist, bbox_inches="tight", dpi=150); plt.close()
    plt.figure(); stats.probplot(residuals, dist="norm", plot=plt); plt.title("Residuals QQ-plot")
    plt.savefig(out_qq, bbox_inches="tight", dpi=150); plt.close()

def _transform_last(pipeline, X):
    Z = X
    if hasattr(pipeline, "named_steps"):
        if "poly" in pipeline.named_steps and pipeline.named_steps["poly"] != "passthrough":
            Z = pipeline.named_steps["poly"].transform(Z)
        if "scaler" in pipeline.named_steps:
            Z = pipeline.named_steps["scaler"].transform(Z)
    return Z

def compute_prediction_bands(pipeline, X_train, y_train, X_grid, conf=0.95):
    reg = pipeline.named_steps.get("reg", pipeline)
    if not hasattr(reg, "coef_"): return None
    Zt = _transform_last(pipeline, X_train)
    Zg = _transform_last(pipeline, X_grid)
    W = np.c_[np.ones(len(Zt)), Zt]
    w = np.r_[reg.intercept_, reg.coef_]
    yhat_tr = W @ w
    resid = y_train - yhat_tr
    n, p = W.shape
    s2 = np.sum(resid**2) / max(n-p, 1)
    try: XtX_inv = np.linalg.inv(W.T @ W)
    except np.linalg.LinAlgError: XtX_inv = np.linalg.pinv(W.T @ W)
    Wg = np.c_[np.ones(len(Zg)), Zg]
    yhat = Wg @ w
    h = np.sum(Wg @ XtX_inv * Wg, axis=1)
    from scipy.stats import t
    tval = t.ppf(0.975, df=max(n-p, 1))
    se_pred = np.sqrt(s2 * (1 + h))
    pi_low, pi_high = yhat - tval*se_pred, yhat + tval*se_pred
    return dict(y_hat=yhat, pi_low=pi_low, pi_high=pi_high)

def crossval_scores(pipe, X, y, kfold):
    kf = KFold(n_splits=kfold, shuffle=True, random_state=42)
    mae = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_absolute_error").mean()
    try:
        rmse = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error").mean()
    except ValueError:
        mse = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_squared_error").mean()
        rmse = np.sqrt(mse)
    r2 = cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()
    return mae, rmse, r2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/study_hours.csv")
    ap.add_argument("--model", type=str, default="models/adv_model.pkl")
    ap.add_argument("--model_type", type=str, default="poly", choices=["linear","poly","ridge","lasso","huber","ransac"])
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--outdir", type=str, default="outputs/adv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    df = load_csv(args.data)
    X = df[["hours"]].values.astype(float)
    y = df["score"].values.astype(float)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state)
    pipe = build_pipeline(args.model_type, args.degree, args.alpha)
    pipe.fit(Xtr, ytr)

    ypred = pipe.predict(Xte)
    mae = mean_absolute_error(yte, ypred)
    try: rmse = mean_squared_error(yte, ypred, squared=False)
    except TypeError: rmse = np.sqrt(mean_squared_error(yte, ypred))
    r2  = r2_score(yte, ypred)

    cv_mae, cv_rmse, cv_r2 = crossval_scores(pipe, X, y, args.kfold)

    plot_residuals(ytr, pipe.predict(Xtr),
                   os.path.join(args.outdir, "residuals_hist.png"),
                   os.path.join(args.outdir, "residuals_qq.png"))

    if args.model_type in {"linear","poly","ridge","lasso"}:
        grid = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
        bands = compute_prediction_bands(pipe, Xtr, ytr, grid)
        if bands:
            import matplotlib.pyplot as plt
            plt.figure()
            plt.scatter(X, y, alpha=0.6, label="Data")
            order = np.argsort(grid.flatten())
            g = grid.flatten()[order]
            plt.plot(g, bands["y_hat"][order], label="Fit", linewidth=2)
            plt.fill_between(g, bands["pi_low"][order], bands["pi_high"][order], alpha=0.2, label="95% PI")
            plt.xlabel("Hours"); plt.ylabel("Score"); plt.legend()
            plt.savefig(os.path.join(args.outdir, "fit_with_PI.png"), bbox_inches="tight", dpi=150)
            plt.close()

    joblib.dump(pipe, args.model)
    metrics = {
        "model_type": args.model_type, "degree": args.degree, "alpha": args.alpha,
        "test_size": args.test_size, "kfold": args.kfold,
        "test_mae": round(float(mae),4), "test_rmse": round(float(rmse),4), "test_r2": round(float(r2),4),
        "cv_mae": round(float(cv_mae),4), "cv_rmse": round(float(cv_rmse),4), "cv_r2": round(float(cv_r2),4),
    }
    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("ĐÃ TRAIN XONG (nâng cấp)!")
    print("Model:", args.model)
    print("Outputs:", os.path.abspath(args.outdir))
    print("Metrics:", json.dumps(metrics, ensure_ascii=False))

if __name__ == "__main__":
    main()
