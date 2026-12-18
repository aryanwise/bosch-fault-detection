import json
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None


def best_mcc_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    """Sweep candidate thresholds on validation probabilities to maximize MCC."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_th = 0.50
    best_mcc = -1.0
    for th in thresholds:
        preds = (y_proba >= th).astype(np.int8)
        mcc = matthews_corrcoef(y_true, preds)
        if mcc > best_mcc:
            best_mcc = float(mcc)
            best_th = float(th)
    return best_th, best_mcc


def top_importances(feature_cols: list[str], importances: np.ndarray, k: int = 15) -> dict[str, float]:
    pairs = sorted(zip(feature_cols, importances.tolist()), key=lambda x: x[1], reverse=True)
    return {name: round(float(val), 4) for name, val in pairs[:k]}


def train_models(
    train_parquet: str = "data/processed/train_features_v2.parquet",
    val_parquet: str = "data/processed/val_features_v2.parquet",
    out_dir: str = "outputs/v2",
    use_gpu: bool = False,
) -> dict:
    out_path = Path(out_dir)
    (out_path / "predictions").mkdir(parents=True, exist_ok=True)
    (out_path / "metrics").mkdir(parents=True, exist_ok=True)

    train_df = pl.read_parquet(train_parquet)
    val_df = pl.read_parquet(val_parquet)

    drop_cols = {"Id", "Response"}
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df["Response"].to_numpy().astype(np.int8)

    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val = val_df["Response"].to_numpy().astype(np.int8)

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    preds_data: dict[str, np.ndarray] = {
        "Id": val_df["Id"].to_numpy(),
        "y_true": y_val,
    }
    metrics_report: dict[str, dict] = {
        "meta": {
            "n_features": len(feature_cols),
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "train_positives": int(y_train.sum()),
            "val_positives": int(y_val.sum()),
            "scale_pos_weight": float(scale_pos_weight),
        }
    }

    # 1. Baseline: Logistic Regression
    logreg_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    logreg_pipe.fit(X_train, y_train)
    val_proba_lr = logreg_pipe.predict_proba(X_val)[:, 1]
    th_lr, mcc_lr = best_mcc_threshold(y_val, val_proba_lr)
    pr_auc_lr = float(average_precision_score(y_val, val_proba_lr))
    preds_data["proba_logreg"] = val_proba_lr
    metrics_report["logreg_baseline"] = {
        "pr_auc": pr_auc_lr,
        "best_threshold": th_lr,
        "best_mcc": mcc_lr,
    }
    print(f"[LogReg Baseline] PR-AUC: {pr_auc_lr:.4f} | Best MCC: {mcc_lr:.4f} @ th={th_lr:.2f}")

    # 2. LightGBM (monitors PR-AUC instead of logloss to prevent iter-1 stopping)
    if lgb is not None:
        lgb_params = {
            "n_estimators": 800,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 100,
            "subsample_for_bin": 200_000,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "subsample_freq": 1,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": scale_pos_weight,
            "metric": "average_precision",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        val_proba_lgb = lgb_model.predict_proba(X_val)[:, 1]
        th_lgb, mcc_lgb = best_mcc_threshold(y_val, val_proba_lgb)
        pr_auc_lgb = float(average_precision_score(y_val, val_proba_lgb))
        preds_data["proba_lgbm"] = val_proba_lgb
        metrics_report["lightgbm"] = {
            "pr_auc": pr_auc_lgb,
            "best_threshold": th_lgb,
            "best_mcc": mcc_lgb,
            "best_iteration": int(getattr(lgb_model, "best_iteration_", lgb_params["n_estimators"])),
            "top_features": top_importances(feature_cols, lgb_model.feature_importances_),
        }
        print(
            f"[LightGBM]        PR-AUC: {pr_auc_lgb:.4f} | Best MCC: {mcc_lgb:.4f} @ th={th_lgb:.2f} "
            f"(iter={metrics_report['lightgbm']['best_iteration']})"
        )

    # 3. XGBoost
    if xgb is not None:
        xgb_params = {
            "n_estimators": 800,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 50,
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
            "device": "cuda" if use_gpu else "cpu",
        }
        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        if use_gpu:
            xgb_model.set_params(device="cpu")
        val_proba_xgb = xgb_model.predict_proba(X_val)[:, 1]
        th_xgb, mcc_xgb = best_mcc_threshold(y_val, val_proba_xgb)
        pr_auc_xgb = float(average_precision_score(y_val, val_proba_xgb))
        preds_data["proba_xgb"] = val_proba_xgb
        metrics_report["xgboost"] = {
            "pr_auc": pr_auc_xgb,
            "best_threshold": th_xgb,
            "best_mcc": mcc_xgb,
            "best_iteration": int(getattr(xgb_model, "best_iteration", xgb_params["n_estimators"])),
            "top_features": top_importances(feature_cols, xgb_model.feature_importances_),
        }
        print(
            f"[XGBoost]         PR-AUC: {pr_auc_xgb:.4f} | Best MCC: {mcc_xgb:.4f} @ th={th_xgb:.2f} "
            f"(iter={metrics_report['xgboost']['best_iteration']})"
        )

    preds_df = pl.DataFrame(preds_data)
    preds_path = out_path / "predictions" / "val_predictions.parquet"
    preds_df.write_parquet(preds_path, compression="zstd")

    metrics_path = out_path / "metrics" / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_report, indent=2))

    print(f"\nSaved predictions -> {preds_path}")
    print(f"Saved metrics     -> {metrics_path}")
    return metrics_report


if __name__ == "__main__":
    train_models()
