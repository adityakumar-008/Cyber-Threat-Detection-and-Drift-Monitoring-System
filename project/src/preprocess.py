"""
preprocess.py
-------------
Cleans and transforms raw network-flow records into model-ready
numeric features: categorical encoding (protocol, flag) + scaling
of continuous features (duration, packet_count, byte_count).

fit_preprocessor()  -> fits encoders/scaler on the reference (training) data
apply_preprocessor() -> applies already-fitted encoders/scaler to new data
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

NUMERIC_COLS = ["duration", "packet_count", "byte_count"]
CATEGORICAL_COLS = ["protocol", "flag"]
LABEL_MAP = {"Normal": 0, "Suspicious": 1, "Malicious": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop duplicates/nulls, clip invalid negatives."""
    df = df.drop_duplicates().dropna(subset=NUMERIC_COLS + CATEGORICAL_COLS)
    for c in NUMERIC_COLS:
        df[c] = df[c].clip(lower=0)
    return df.reset_index(drop=True)


def fit_preprocessor(df: pd.DataFrame, save_path="models/preprocessor.joblib"):
    df = clean(df)
    encoders = {}
    for c in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[c + "_enc"] = le.fit_transform(df[c])
        encoders[c] = le

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[NUMERIC_COLS])
    for i, c in enumerate(NUMERIC_COLS):
        df[c + "_scaled"] = scaled[:, i]

    feature_cols = [c + "_scaled" for c in NUMERIC_COLS] + [c + "_enc" for c in CATEGORICAL_COLS]
    X = df[feature_cols].values
    y = df["label"].map(LABEL_MAP).values

    artifact = {"encoders": encoders, "scaler": scaler, "feature_cols": feature_cols}
    joblib.dump(artifact, save_path)
    return X, y, artifact


def apply_preprocessor(df: pd.DataFrame, artifact=None, load_path="models/preprocessor.joblib"):
    if artifact is None:
        artifact = joblib.load(load_path)
    df = clean(df)
    encoders, scaler, feature_cols = artifact["encoders"], artifact["scaler"], artifact["feature_cols"]

    for c in CATEGORICAL_COLS:
        le = encoders[c]
        # map unseen categories to -1 instead of raising
        df[c + "_enc"] = df[c].map(lambda v: le.transform([v])[0] if v in le.classes_ else -1)

    scaled = scaler.transform(df[NUMERIC_COLS])
    for i, c in enumerate(NUMERIC_COLS):
        df[c + "_scaled"] = scaled[:, i]

    X = df[feature_cols].values
    y = df["label"].map(LABEL_MAP).values if "label" in df else None
    return X, y, df
