"""Tests for data cleaning, features, model selection and the API.

The API tests need a trained model (models/churn_model.joblib); CI trains one first.
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import MODEL_PATH, app
from src.churn.data import CATEGORICAL, NUMERIC, clean, load_data, split
from src.churn.features import ENGINEERED, FeatureEngineer, build_preprocessor
from src.churn.train import best_threshold, recall_at_top, select_model

EXAMPLE = app.openapi()["components"]["schemas"]["Customer"]["example"]


def raw_row(**overrides):
    row = {"customerID": "0000-TEST", **EXAMPLE, "SeniorCitizen": 0, "TotalCharges": "171.0", "Churn": "Yes"}
    row.update(overrides)
    return pd.DataFrame([row])


def test_clean_fixes_blank_total_charges_and_drops_id():
    df = clean(raw_row(tenure=0, TotalCharges=" "))
    assert df.loc[0, "TotalCharges"] == 0.0
    assert "customerID" not in df
    assert df.loc[0, "SeniorCitizen"] == "No"
    assert df.loc[0, "Churn"] == 1


def test_real_data_has_no_missing_values_after_cleaning():
    df = load_data()
    assert len(df) == 7043
    assert not df[NUMERIC + CATEGORICAL].isna().any().any()


def test_split_is_stratified_and_disjoint():
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)
    assert len(X_train) + len(X_val) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(X_test.index)
    for y in (y_train, y_val, y_test):
        assert abs(y.mean() - df["Churn"].mean()) < 0.01


def test_feature_engineer_adds_expected_columns():
    df = clean(raw_row(tenure=10, MonthlyCharges=80.0, TotalCharges="600", OnlineSecurity="Yes", TechSupport="Yes"))
    out = FeatureEngineer().transform(df)
    assert set(ENGINEERED) <= set(out.columns)
    assert out.loc[0, "num_addon_services"] == 3  # OnlineSecurity, TechSupport, StreamingTV
    assert out.loc[0, "avg_monthly_spend"] == 60.0
    assert out.loc[0, "charge_increase"] == 20.0
    assert out.loc[0, "is_new_customer"] == 1


def test_preprocessor_ignores_unseen_categories():
    df = clean(pd.concat([raw_row(), raw_row(PaymentMethod="Crypto")])).drop(columns="Churn")
    prep = build_preprocessor().fit(df.iloc[[0]])
    assert prep.transform(df).shape[0] == 2


def test_one_standard_error_rule_prefers_simpler_model():
    results = {
        "logistic_regression": {"cv_roc_auc": 0.840, "cv_roc_auc_std": 0.02},
        "random_forest": {"cv_roc_auc": 0.850, "cv_roc_auc_std": 0.02},
        "xgboost": {"cv_roc_auc": 0.845, "cv_roc_auc_std": 0.02},
    }
    assert select_model(results) == "logistic_regression"
    results["logistic_regression"]["cv_roc_auc"] = 0.80  # now clearly worse
    assert select_model(results) == "random_forest"


def test_threshold_and_recall_at_top():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    assert 0.4 < best_threshold(y, p) <= 0.8
    assert recall_at_top(np.array([1, 0, 0, 0, 1]), np.array([0.9, 0.8, 0.1, 0.2, 0.3]), share=0.2) == 0.5


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")


@needs_model
def test_api_predicts_example_customer():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        body = client.post("/predict", json=EXAMPLE).json()
        assert 0 <= body["churn_probability"] <= 1
        assert body["risk_level"] in {"low", "medium", "high"}


@needs_model
def test_api_loyal_customer_scores_lower_than_new_customer():
    loyal = {**EXAMPLE, "tenure": 70, "Contract": "Two year", "TotalCharges": 5985.0,
             "PaymentMethod": "Credit card (automatic)", "TechSupport": "Yes", "OnlineSecurity": "Yes"}
    with TestClient(app) as client:
        new_p, loyal_p = [r["churn_probability"] for r in client.post("/predict/batch", json=[EXAMPLE, loyal]).json()]
    assert loyal_p < new_p


@needs_model
def test_api_rejects_invalid_input():
    with TestClient(app) as client:
        assert client.post("/predict", json={**EXAMPLE, "Contract": "Weekly"}).status_code == 422
        assert client.post("/predict", json={**EXAMPLE, "tenure": -3}).status_code == 422
