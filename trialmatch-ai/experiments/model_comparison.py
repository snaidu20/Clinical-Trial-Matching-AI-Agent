"""
Standalone model comparison with ROC / PR / bar-chart plots.
"""
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main(output_dir: str = "experiments/results"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        roc_curve, auc, precision_recall_curve,
        precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from config import MODELS_DIR
    from src.data_processing.data_loader import load_all_data, generate_eligibility_labels
    from src.feature_engineering.feature_builder import build_feature_matrix
    from src.ml_models.eligibility_model import get_all_model_names, get_model

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trials_df, patients_df = load_all_data()
    pairs_df = generate_eligibility_labels(patients_df, trials_df, n_pairs=10000)
    X, y = build_feature_matrix(pairs_df, patients_df, trials_df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr,  ax_pr  = plt.subplots(figsize=(8, 6))
    results = {}

    colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    for color, name in zip(colors, get_all_model_names()):
        logger.info(f"Training {name} …")
        base = get_model(name)
        steps = [("scaler", StandardScaler()), ("model", base)] if name == "logistic_regression" else [("model", base)]
        pipe = Pipeline(steps)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        y_prob = pipe.predict_proba(X_te)[:, 1]

        metrics = {
            "precision":     round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
            "recall":        round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
            "f1":            round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
            "roc_auc":       round(float(roc_auc_score(y_te, y_prob)), 4),
            "avg_precision": round(float(average_precision_score(y_te, y_prob)), 4),
        }
        results[name] = metrics
        logger.info(f"  {name}: {metrics}")

        fpr, tpr, _ = roc_curve(y_te, y_prob)
        ax_roc.plot(fpr, tpr, color=color, label=f"{name} (AUC={metrics['roc_auc']:.3f})")

        prec, rec, _ = precision_recall_curve(y_te, y_prob)
        ax_pr.plot(rec, prec, color=color, label=f"{name} (AP={metrics['avg_precision']:.3f})")

    # ROC plot
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set(xlabel="FPR", ylabel="TPR", title="ROC Curves — TrialMatchAI")
    ax_roc.legend(); ax_roc.grid(alpha=0.3); fig_roc.tight_layout()
    fig_roc.savefig(out / "roc_curves.png", dpi=150); plt.close(fig_roc)

    # PR plot
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="PR Curves — TrialMatchAI")
    ax_pr.legend(); ax_pr.grid(alpha=0.3); fig_pr.tight_layout()
    fig_pr.savefig(out / "pr_curves.png", dpi=150); plt.close(fig_pr)

    # Bar chart
    metrics_to_plot = ["precision", "recall", "f1", "roc_auc"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, metric in zip(axes, metrics_to_plot):
        names = list(results.keys())
        vals  = [results[m][metric] for m in names]
        bars  = ax.bar(names, vals, color=colors[:len(names)])
        ax.set_title(metric.upper().replace("_", "-"))
        ax.set_ylim(0, 1.05)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{v:.3f}", ha="center", fontsize=8)
    fig.suptitle("TrialMatchAI Model Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "model_comparison_bars.png", dpi=150); plt.close(fig)

    df = pd.DataFrame(results).T
    df.to_csv(out / "model_metrics.csv")
    logger.info(f"\n{df.to_string()}")
    logger.info(f"Plots saved → {out}")
    return df


if __name__ == "__main__":
    main()
