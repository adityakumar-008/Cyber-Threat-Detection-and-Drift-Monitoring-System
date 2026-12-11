"""
detect.py
---------
Loads the trained model + preprocessor and classifies network-flow
records as Normal / Suspicious / Malicious, attaching a confidence
score to each prediction (the "Real-Time Detection Module" /
"ML Threat Detection" component from the architecture diagram).
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from preprocess import apply_preprocessor, INV_LABEL_MAP  # noqa: E402

MODEL_PATH = "models/threat_model.joblib"
PREP_PATH = "models/preprocessor.joblib"


def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(PREP_PATH)):
        raise FileNotFoundError(
            "Model artifacts not found. Run `python src/train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    prep = joblib.load(PREP_PATH)
    return model, prep


def classify_batch(df: pd.DataFrame, model=None, prep_artifact=None) -> pd.DataFrame:
    """Return the input dataframe with predicted_label, confidence,
    and severity columns attached."""
    if model is None or prep_artifact is None:
        model, prep_artifact = load_artifacts()

    X, _, df_clean = apply_preprocessor(df, artifact=prep_artifact)
    proba = model.predict_proba(X)
    preds = np.argmax(proba, axis=1)
    confidence = proba[np.arange(len(preds)), preds]

    df_clean["predicted_label"] = [INV_LABEL_MAP[p] for p in preds]
    df_clean["confidence"] = confidence.round(3)
    return df_clean


if __name__ == "__main__":
    sample = pd.read_csv("data/current_dataset.csv").sample(10, random_state=1)
    result = classify_batch(sample)
    print(result[["protocol", "flag", "duration", "packet_count",
                   "byte_count", "label", "predicted_label", "confidence"]])
