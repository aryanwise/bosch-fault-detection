import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    # preds_path: str = "outputs/predictions/val_predictions.parquet",
    preds_path: str = "outputs/predictions/val_predictions_2.parquet",
    out_dir: str = "outputs",
) -> dict:
    out_path = Path(out_dir)
    fig_dir = out_path / "figures"
    metrics_dir = out_path / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet(preds_path)
    y_true = df["y_true"].to_numpy().astype(np.int8)

    model_cols = [c for c in df.columns if c.startswith("proba_")]
    thresholds = np.linspace(0.01, 0.99, 99)
    summary: dict[str, dict] = {}

    plt.figure(figsize=(7, 5))
    for col in model_cols:
        name = col.replace("proba_", "")
        y_proba = df[col].to_numpy()
        pr_auc = float(average_precision_score(y_true, y_proba))

        best_th = 0.50
        best_mcc = -1.0
        mccs = []
        for th in thresholds:
            y_pred = (y_proba >= th).astype(np.int8)
            mcc = float(matthews_corrcoef(y_true, y_pred))
            mccs.append(mcc)
            if mcc > best_mcc:
                best_mcc = mcc
                best_th = float(th)

        y_pred_best = (y_proba >= best_th).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_best, labels=[0, 1]).ravel()

        summary[name] = {
            "pr_auc": pr_auc,
            "best_threshold": best_th,
            "best_mcc": best_mcc,
            "precision_at_best": float(precision_score(y_true, y_pred_best, zero_division=0)),
            "recall_at_best": float(recall_score(y_true, y_pred_best, zero_division=0)),
            "f1_at_best": float(f1_score(y_true, y_pred_best, zero_division=0)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        plt.plot(rec, prec, label=f"{name} (PR-AUC={pr_auc:.4f})")

        print(
            f"[{name}] PR-AUC={pr_auc:.4f} | Best MCC={best_mcc:.4f} @ th={best_th:.2f} "
            f"| TP={tp}, FP={fp}, FN={fn}"
        )

    baseline_rate = float(y_true.mean())
    plt.axhline(baseline_rate, linestyle="--", color="gray", label=f"No-skill ({baseline_rate:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curves (Bosch Fault Detection)")
    plt.legend()
    plt.tight_layout()
    # plt.savefig(fig_dir / "pr_curves.png", dpi=150)
    plt.savefig(fig_dir / "pr_curves_2.png", dpi=150)
    plt.close()

    # eval_path = metrics_dir / "evaluation_summary.json"
    eval_path = metrics_dir / "evaluation_summary_2.json"
    eval_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved evaluation summary -> {eval_path}")
    # print(f"Saved PR curve plot      -> {fig_dir / 'pr_curves.png'}")
    print(f"Saved PR curve plot      -> {fig_dir / 'pr_curves_2.png'}")
    return summary


if __name__ == "__main__":
    evaluate_predictions()
