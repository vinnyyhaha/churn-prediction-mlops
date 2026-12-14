"""Load and clean the IBM Telco Customer Churn dataset."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
TARGET = "Churn"
RANDOM_STATE = 42

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and drop columns that must not be used as features."""
    df = df.copy()
    # TotalCharges is text in the raw file. 11 rows are blank: all are brand-new
    # customers (tenure 0) who have not been billed yet, so 0 is the true value.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0.0)
    # SeniorCitizen is 0/1 but means yes/no, so treat it as a category like the others.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"])
    # customerID is a random identifier: keeping it would let a model memorise rows.
    df = df.drop(columns=["customerID"], errors="ignore")
    if TARGET in df:
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def split(df: pd.DataFrame):
    """60% train, 20% validation (for choosing the threshold), 20% test (touched once).

    Stratified so each split keeps the same ~26.5% churn rate.
    """
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
