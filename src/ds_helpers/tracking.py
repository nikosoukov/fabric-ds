"""MLflow helpers: the five standard run tags and evaluation artifacts.

MLflow and matplotlib are imported inside the functions, so the metric and cleaning helpers
import and test without them.
"""
from __future__ import annotations

import os

STANDARD_TAG_KEYS = ("owner", "purpose", "data_version", "git_commit", "feature_set")


def standard_tags(
    owner: str,
    purpose: str,
    data_version: str | int,
    feature_set: str,
    git_commit: str | None = None,
) -> dict[str, str]:
    """Return the five tags every run carries: owner, purpose, data_version, git_commit, feature_set.

    `git_commit` falls back to the GIT_COMMIT environment variable, then to "n/a".
    """
    return {
        "owner": owner,
        "purpose": purpose,
        "data_version": str(data_version),
        "git_commit": git_commit or os.environ.get("GIT_COMMIT", "n/a"),
        "feature_set": feature_set,
    }


def log_eval_plots(y_true, y_score, prefix: str = "") -> None:
    """Log ROC and calibration plots as MLflow figures on the active run."""
    import matplotlib.pyplot as plt
    import mlflow
    import numpy as np
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve

    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_score, dtype=float)

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{prefix}ROC (test)".strip())
    ax.legend()
    mlflow.log_figure(fig, f"{prefix}roc_test.png")
    plt.close(fig)

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mean_pred, frac_pos, marker="o", label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title(f"{prefix}Calibration (test)".strip())
    ax.legend()
    mlflow.log_figure(fig, f"{prefix}calibration_test.png")
    plt.close(fig)


def log_importance_plot(feature_names, importances, title: str, artifact_file: str) -> None:
    """Log a horizontal bar chart of feature importances (top 20) as an MLflow figure."""
    import matplotlib.pyplot as plt
    import mlflow
    import numpy as np

    names = np.asarray(feature_names)
    values = np.asarray(importances, dtype=float)
    order = np.argsort(values)[-20:]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(names[order], values[order])
    ax.set_title(title)
    fig.tight_layout()
    mlflow.log_figure(fig, artifact_file)
    plt.close(fig)
