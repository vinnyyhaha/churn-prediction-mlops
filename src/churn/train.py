"""Train and compare churn models, track every run in MLflow, and save the best one.

Run: python -m src.churn.train
Then browse the runs: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import json
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .data import RANDOM_STATE, ROOT, load_data, split
from .features import build_preprocessor

warnings.filterwarnings("ignore", category=UserWarning)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPERIMENT = "telco-churn"
TRUSTED_TYPES = ["sklearn.tree._tree.Tree", "src.churn.features.FeatureEngineer"]


def candidates(pos_weight: float) -> dict:
    """Models to compare. Churners are only ~26% of customers, so each model is told
    to weight them more; otherwise it can score well by mostly predicting "stays"."""
    return {
        "baseline_majority": (DummyClassifier(strategy="most_frequent"), True),
        "logistic_regression": (
            LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"), True),
        "random_forest": (
            RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                   n_jobs=-1, random_state=RANDOM_STATE), False),
        "xgboost": (
            XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=pos_weight,
                          eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=4), False),
    }


SIMPLEST_FIRST = ["logistic_regression", "random_forest", "xgboost"]


def select_model(results: dict) -> str:
    """One-standard-error rule: the simplest model within 1 std of the best mean score."""
    top = max(SIMPLEST_FIRST, key=lambda n: results[n]["cv_roc_auc"])
    bar = results[top]["cv_roc_auc"] - results[top]["cv_roc_auc_std"]
    return next(n for n in SIMPLEST_FIRST if results[n]["cv_roc_auc"] >= bar)


def make_pipeline(model, scale_numeric: bool) -> Pipeline:
    # Tree models don't need scaling; linear models do.
    return Pipeline([("prep", build_preprocessor(scale_numeric)), ("model", model)])


def best_threshold(y_true, proba) -> float:
    """The probability cut-off with the best F1 on validation data (default 0.5 is arbitrary)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_at_top(y_true, proba, share: float = 0.2) -> float:
    """If the retention team can only call the riskiest 20% of customers,
    what share of all churners would they reach?"""
    n = int(len(proba) * share)
    top = np.argsort(proba)[::-1][:n]
    return float(np.asarray(y_true)[top].sum() / np.asarray(y_true).sum())


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "recall_at_top20pct": recall_at_top(y_true, proba),
    }


def save_plots(pipeline, X_val, y_val, X_test, y_test, threshold) -> list:
    REPORTS_DIR.mkdir(exist_ok=True)
    paths = []

    proba = pipeline.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int), display_labels=["Stays", "Churns"], cmap="Blues", ax=ax)
    ax.set_title(f"Test set, threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    paths.append(REPORTS_DIR / "confusion_matrix.png")
    plt.close(fig)

    # Permutation importance: how much validation ROC-AUC drops when one raw column is shuffled.
    result = permutation_importance(pipeline, X_val, y_val, scoring="roc_auc", n_repeats=5,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    importance = pd.Series(result.importances_mean, index=X_val.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    importance.plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Top 10 features (permutation importance)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    paths.append(REPORTS_DIR / "feature_importance.png")
    plt.close(fig)
    return paths, importance.sort_values(ascending=False).round(4).to_dict()


def main():
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"rows: train {len(X_train)}, validation {len(X_val)}, test {len(X_test)}; "
          f"churn rate {y_train.mean():.1%}\n")

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Compare models with 5-fold cross-validation on the training set only.
    results = {}
    for name, (model, scale) in candidates(pos_weight).items():
        pipeline = make_pipeline(model, scale)
        with mlflow.start_run(run_name=f"cv-{name}"):
            scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"])
            roc, pr = scores["test_roc_auc"], scores["test_average_precision"]
            mlflow.log_params({"model": name, **{k: v for k, v in model.get_params().items()
                                                 if isinstance(v, (int, float, str, bool)) and v is not None}})
            mlflow.log_metrics({"cv_roc_auc": roc.mean(), "cv_roc_auc_std": roc.std(), "cv_pr_auc": pr.mean()})
        results[name] = {"cv_roc_auc": roc.mean(), "cv_roc_auc_std": roc.std(), "cv_pr_auc": pr.mean()}
        print(f"{name:<20} ROC-AUC {roc.mean():.3f} ± {roc.std():.3f}   PR-AUC {pr.mean():.3f}")

    # 2. Pick a model with the one-standard-error rule: take the simplest model whose
    #    cross-validated ROC-AUC is within one standard deviation of the top score.
    #    Gaps smaller than the fold-to-fold noise are not real differences.
    best = select_model(results)
    model, scale = candidates(pos_weight)[best]
    top = max(SIMPLEST_FIRST, key=lambda n: results[n]["cv_roc_auc"])
    print(f"\nhighest CV ROC-AUC: {top}; chosen by one-standard-error rule: {best}")

    with mlflow.start_run(run_name=f"final-{best}"):
        pipeline = make_pipeline(model, scale).fit(X_train, y_train)
        # 3. Choose the decision threshold on validation data, never on test data.
        threshold = best_threshold(y_val, pipeline.predict_proba(X_val)[:, 1])
        val_metrics = evaluate(y_val, pipeline.predict_proba(X_val)[:, 1], threshold)
        # 4. Score the untouched test set exactly once.
        test_metrics = evaluate(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)
        default_metrics = evaluate(y_test, pipeline.predict_proba(X_test)[:, 1], 0.5)
        plots, importance = save_plots(pipeline, X_val, y_val, X_test, y_test, threshold)

        mlflow.log_params({"model": best, "threshold": round(threshold, 4)})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        for p in plots:
            mlflow.log_artifact(str(p))
        # MLflow saves models with skops, which only loads types on an allow-list. These two
        # are our own feature step and scikit-learn's tree storage, both created by this script.
        mlflow.sklearn.log_model(
            pipeline, name="model", input_example=X_train.head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "churn_model.joblib")
    card = {
        "model": best,
        "selection": "one-standard-error rule on 5-fold CV ROC-AUC (simplest model within 1 std of the best)",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": "IBM Telco Customer Churn, 7,043 customers",
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "threshold": round(threshold, 4),
        "cv_comparison": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "test_metrics_at_0.5": {k: round(v, 4) for k, v in default_metrics.items()},
        "top_features": importance,
    }
    (MODELS_DIR / "model_card.json").write_text(json.dumps(card, indent=2))

    print(f"threshold chosen on validation: {threshold:.3f}")
    print("test metrics:", {k: round(v, 3) for k, v in test_metrics.items()})
    print("test metrics at 0.5:", {k: round(v, 3) for k, v in default_metrics.items()})
    print("top features:", list(importance)[:5])


if __name__ == "__main__":
    main()
