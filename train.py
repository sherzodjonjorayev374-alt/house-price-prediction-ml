"""Compare regression models on California Housing and save the best pipeline."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def add_features(df):
    df = df.copy()
    df["RoomsPerPerson"] = df["AveRooms"] / df["AveOccup"]
    df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"]
    return df


def main():
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target  # target: median house value (x $100k)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, random_state=42),
    }
    results = {}
    for name, model in candidates.items():
        pipe = Pipeline([("features", FunctionTransformer(add_features)), ("scale", StandardScaler()), ("model", model)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2", n_jobs=-1)
        results[name] = {"cv_r2_mean": float(cv.mean()), "cv_r2_std": float(cv.std()), "pipe": pipe}
        print(f"{name:18s} CV R2 = {cv.mean():.4f} ± {cv.std():.4f}")

    best = max(results, key=lambda k: results[k]["cv_r2_mean"])
    pipe = results[best]["pipe"].fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    metrics = {
        "best_model": best,
        "test_r2": float(r2_score(y_te, pred)),
        "test_mae": float(mean_absolute_error(y_te, pred)),
        "test_rmse": float(root_mean_squared_error(y_te, pred)),
        "cv": {k: {m: v[m] for m in ("cv_r2_mean", "cv_r2_std")} for k, v in results.items()},
    }
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open("metrics.json", "w"), indent=2)
    joblib.dump({"pipeline": pipe, "features": list(X.columns)}, "model.joblib")

    if hasattr(pipe["model"], "feature_importances_"):
        names = list(add_features(X.head(1)).columns)
        imp = pd.Series(pipe["model"].feature_importances_, index=names).sort_values(ascending=False)
        print("\nTop features:\n", imp.head(6).round(3).to_string())


if __name__ == "__main__":
    main()
