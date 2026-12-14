# Customer Churn Prediction: end-to-end ML with MLOps

[![CI](https://github.com/vinnyyhaha/churn-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/vinnyyhaha/churn-prediction-mlops/actions/workflows/ci.yml)

**▶ Live demo:** https://huggingface.co/spaces/vinnyyhaha/churn-predictor (fill in a customer and see their churn risk)

Predicts which telecom customers are likely to cancel, so a retention team can contact them first. It covers the full path from raw CSV to a tested, containerised prediction API: cleaning, feature engineering, model comparison with cross-validation, experiment tracking in MLflow, threshold selection, a FastAPI service, Docker, and CI that retrains and checks the model on every push.

**Stack:** Python · pandas · scikit-learn · XGBoost · MLflow · FastAPI · Pydantic · Docker · GitHub Actions · pytest

**Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers and 19 features (contract, tenure, services, billing). 26.5% of customers churned.

## Pipeline

```
raw CSV ─► clean ─► split 60/20/20 (stratified) ─► 5-fold CV on train: compare 4 models ─► MLflow
                                                         │
                     choose model (one-standard-error rule)
                                                         │
             fit on train ─► pick threshold on validation ─► score test once ─► model + model card
                                                                                      │
                                                         FastAPI /predict ◄─ Docker ◄─┘
```

- **Cleaning** (`src/churn/data.py`): `TotalCharges` is text in the raw file, and 11 rows are blank. All 11 are brand-new customers (tenure 0), so the correct value is 0, not a guess. `customerID` is dropped so a model can't memorise rows.
- **Features** (`src/churn/features.py`): four business features (number of add-on services, average monthly spend, recent price increase, first-year customer), plus scaling and one-hot encoding. Everything lives inside one scikit-learn `Pipeline`, so training and serving run identical code and nothing is learned from validation or test data.
- **Class imbalance:** churners are only 26.5% of customers, so models use `class_weight="balanced"` / `scale_pos_weight`, and the metrics are ROC-AUC and PR-AUC rather than accuracy. A model that always says "stays" is 73.5% accurate and useless.

## Results

5-fold cross-validation on the training set (4,225 customers):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline (always "stays") | 0.500 | 0.265 |
| **Logistic regression (chosen)** | **0.845 ± 0.020** | **0.661** |
| Random forest | 0.847 ± 0.012 | 0.661 |
| XGBoost | 0.842 ± 0.014 | 0.659 |

**Why logistic regression, when random forest scored highest?** The three models are within 0.005 of each other, which is less than the fold-to-fold variation (0.012–0.020), so the ranking is noise. Following the one-standard-error rule, the pipeline picks the simplest model within one standard deviation of the best. Logistic regression is also faster, smaller (an 8 KB file) and easier to explain to the business.

Held-out test set (1,409 customers, scored once):

| Metric | Value |
|---|---|
| ROC-AUC | 0.832 |
| PR-AUC | 0.621 |
| Recall / precision at the tuned threshold (0.61) | 0.68 / 0.54 |
| Recall / precision at 0.5 | 0.80 / 0.51 |
| Churners caught by calling the riskiest 20% of customers | 47% |

The last row is the business view: if the retention team can only call 1 in 5 customers, the model's ranking reaches 47% of everyone who would leave, versus 20% for random calls.

**An honest finding:** the threshold tuned for F1 on the validation set (0.61) did slightly worse on the test set than the default 0.5 (F1 0.604 vs 0.622). With only about 1,400 validation rows the F1 curve is flat and noisy, so tuning overfit a little. In practice the threshold should come from the business cost of a missed churner versus an unneeded discount, chosen with the retention team.

**What drives churn** (permutation importance, `reports/feature_importance.png`): tenure, total charges, contract type, internet service and monthly charges. New customers on month-to-month contracts with fibre internet are the highest-risk group. (Shuffling `tenure` also breaks the engineered features built from it, which adds to its importance.)

## MLOps

- **Experiment tracking:** every cross-validation run and the final model are logged to MLflow, with parameters, metrics, plots and the model artifact. Browse them with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
- **Model card:** `models/model_card.json` records the model, its threshold, data split, all scores and top features, and the API serves it at `/model`.
- **CI** (`.github/workflows/ci.yml`): on every push it retrains from scratch, runs the tests, **fails the build if test ROC-AUC drops below 0.80**, then builds the Docker image and calls the API inside it.
- **Input validation:** the API rejects impossible inputs (an unknown contract type, negative tenure) with a 422 error instead of returning a wrong prediction.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # on macOS, XGBoost also needs: brew install libomp

python -m src.churn.train              # trains, compares, logs to MLflow, saves the model
pytest                                 # 10 tests
uvicorn api.main:app --reload          # API with interactive docs at http://localhost:8000/docs
```

```bash
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

**API**

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Status and model version |
| GET | `/model` | The model card (metrics, threshold, features) |
| POST | `/predict` | `churn_probability`, `will_churn`, `risk_level` for one customer |
| POST | `/predict/batch` | The same for up to 1,000 customers |

## Next steps
- Set the threshold from retention costs instead of F1.
- Calibrate the probabilities so "0.7" really means a 70% chance.
- Monitor data drift on incoming requests (for example, a sudden shift in the contract mix).
