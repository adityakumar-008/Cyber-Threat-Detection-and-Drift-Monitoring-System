"""
train_model.py
--------------
Trains the ML threat-detection model on the reference dataset and
saves the best-performing classifier + preprocessing artifacts to
models/. Run directly:

    python src/train_model.py
"""
import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

sys.path.append(os.path.dirname(__file__))
from preprocess import fit_preprocessor, INV_LABEL_MAP  # noqa: E402

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
        "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
        "f1": f1_score(y_test, preds, average="weighted", zero_division=0),
    }
    return metrics


def main():
    os.makedirs("models", exist_ok=True)
    ref_path = "data/reference_dataset.csv"
    if not os.path.exists(ref_path):
        import nsl_kdd_loader
        if nsl_kdd_loader.available("data"):
            print("Reference dataset not found — loading real NSL-KDD (KDDTrain+)...")
            nsl_kdd_loader.load_reference("data").to_csv(ref_path, index=False)
        else:
            print("Reference dataset not found and no NSL-KDD files in data/ "
                  "— generating synthetic data instead...")
            from data_gen import generate_dataset
            generate_dataset(n=6000, drift=False, seed=42).to_csv(ref_path, index=False)

    df = pd.read_csv(ref_path)
    X, y, _ = fit_preprocessor(df, save_path="models/preprocessor.joblib")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.15,
            eval_metric="mlogloss", random_state=42
        )

    results = []
    best_name, best_model, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        m = evaluate(name, model, X_test, y_test)
        results.append(m)
        print(f"{name:20s} | acc={m['accuracy']:.3f}  prec={m['precision']:.3f}  "
              f"rec={m['recall']:.3f}  f1={m['f1']:.3f}")
        if m["f1"] > best_f1:
            best_name, best_model, best_f1 = name, model, m["f1"]

    joblib.dump(best_model, "models/threat_model.joblib")
    pd.DataFrame(results).to_csv("models/model_comparison.csv", index=False)
    with open("models/best_model.txt", "w") as f:
        f.write(best_name)

    print(f"\nSelected model: {best_name} (F1={best_f1:.3f}) -> models/threat_model.joblib")


if __name__ == "__main__":
    main()
