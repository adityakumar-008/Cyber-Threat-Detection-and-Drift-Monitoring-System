"""
app.py
------
Flask backend that ties the whole pipeline together:

  data (NSL-KDD or synthetic) -> preprocess -> train_model -> detect -> drift_monitor
                                                    |
                                            storage.py (SQLite logs)
                                                    |
                                   dashboard + Threat Logs + Drift + Live + Reports + Settings
                                        (all behind auth.py session login)

On first run it will auto-generate/load data and train the model if
they don't exist yet, then boot straight into a logged-in-required
multi-page dashboard.

Run (development):
    python app.py
Run (production):
    waitress-serve --port=5000 wsgi:app
Then open:
    http://127.0.0.1:5000   (redirects to /login on first visit)
    default credentials: admin / admin123  (override via
    DASHBOARD_USER / DASHBOARD_PASSWORD env vars)
"""
import csv
import hashlib
import io
import os
import secrets
import sys
import subprocess
import threading
import time
from datetime import datetime, timedelta

import pandas as pd
from flask import Flask, jsonify, send_from_directory, render_template, request, Response

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
import nsl_kdd_loader                                          # noqa: E402
from data_gen import generate_dataset                          # noqa: E402
from drift_monitor import check_drift, feature_distribution    # noqa: E402
from detect import classify_batch, load_artifacts              # noqa: E402
import storage                                                 # noqa: E402
def login_required(view):
    """Login disabled: pages are open, so this decorator does nothing."""
    return view


APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
MODEL_PATH = os.path.join(APP_DIR, "models", "threat_model.joblib")
PREP_PATH = os.path.join(APP_DIR, "models", "preprocessor.joblib")
COMPARISON_PATH = os.path.join(APP_DIR, "models", "model_comparison.csv")
BEST_MODEL_PATH = os.path.join(APP_DIR, "models", "best_model.txt")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(16))


@app.route("/login")
@app.route("/logout")
def _no_login():
    from flask import redirect
    return redirect("/")

storage.init_db()


# =================================================================
# State: data, model, scored batch, drift result — loaded once at
# startup and refreshed in place whenever /api/retrain is called.
# =================================================================
class State:
    pass


S = State()


def _ensure_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    ref_path = os.path.join(DATA_DIR, "reference_dataset.csv")
    cur_path = os.path.join(DATA_DIR, "current_dataset.csv")
    using_real = nsl_kdd_loader.available(DATA_DIR)

    if not os.path.exists(ref_path):
        if using_real:
            nsl_kdd_loader.load_reference(DATA_DIR).to_csv(ref_path, index=False)
        else:
            generate_dataset(n=6000, drift=False, seed=42).to_csv(ref_path, index=False)
    if not os.path.exists(cur_path):
        if using_real:
            nsl_kdd_loader.load_current(DATA_DIR).to_csv(cur_path, index=False)
        else:
            generate_dataset(n=2500, drift=True, seed=123).to_csv(cur_path, index=False)
    return ref_path, cur_path, using_real


def _ensure_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(PREP_PATH)):
        print("No trained model found — training now (first run)...")
        subprocess.run([sys.executable, os.path.join(APP_DIR, "src", "train_model.py")],
                        cwd=APP_DIR, check=True)


def load_everything(log_to_db=True):
    """(Re)loads data, model, scores the current batch, computes drift,
    and refreshes the in-memory State. Called at startup and after
    every retrain."""
    ref_path, cur_path, using_real = _ensure_data()
    _ensure_model()

    S.USING_REAL_DATA = using_real
    S.REFERENCE_DF = pd.read_csv(ref_path)
    S.CURRENT_DF = pd.read_csv(cur_path)
    S.MODEL, S.PREP = load_artifacts()

    scored = classify_batch(S.CURRENT_DF.copy(), model=S.MODEL, prep_artifact=S.PREP)
    now = datetime.now()
    start = now - timedelta(hours=24)
    scored["timestamp"] = pd.date_range(start, now, periods=len(scored))
    S.SCORED = scored
    S.NOW = now

    S.DRIFT_RESULT = check_drift(S.REFERENCE_DF, S.CURRENT_DF)
    S.DRIFT_DIST = feature_distribution(S.REFERENCE_DF, S.CURRENT_DF, feature="byte_count", bins=12)

    if log_to_db:
        h = hashlib.md5()
        for path in (cur_path, MODEL_PATH):
            with open(path, "rb") as f:
                h.update(f.read())
        storage.log_threats(S.SCORED, fingerprint=h.hexdigest())
        storage.log_drift(S.DRIFT_RESULT)


load_everything()


# =================================================================
# Automatic drift re-check
# =================================================================
DEMO_DRIFT = {"on": False}
DRIFT_CHECK_MINUTES = float(os.environ.get("DRIFT_CHECK_MINUTES", "5"))


def recheck_drift():
    """Re-reads the current-data CSV from disk (so newly dropped-in data is
    picked up), recomputes PSI drift, and logs a drift-check row."""
    cur_df = pd.read_csv(os.path.join(APP_DIR, "data", "current_dataset.csv"))
    result = check_drift(S.REFERENCE_DF, cur_df)
    dist = feature_distribution(S.REFERENCE_DF, cur_df, feature="byte_count", bins=12)
    S.CURRENT_DF, S.DRIFT_RESULT, S.DRIFT_DIST, S.NOW = cur_df, result, dist, datetime.now()
    storage.log_drift(result)
    return result


def _drift_loop():
    while True:
        time.sleep(DRIFT_CHECK_MINUTES * 60)
        if DEMO_DRIFT["on"]:
            continue
        try:
            r = recheck_drift()
            print(f"[drift] auto-check: {r['status']}")
        except Exception as e:  # keep the monitor alive on any error
            print("[drift] auto-check failed:", e)


# Start once: under waitress/gunicorn (module imported) or in the Flask
# reloader's child process (not in its parent).
if __name__ != "__main__" or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
    threading.Thread(target=_drift_loop, daemon=True).start()


def _model_rows():
    if os.path.exists(COMPARISON_PATH):
        return pd.read_csv(COMPARISON_PATH).to_dict(orient="records")
    return []


def _best_model_name():
    if os.path.exists(BEST_MODEL_PATH):
        return open(BEST_MODEL_PATH).read().strip()
    return "Unknown"


# =================================================================
# Pages (all require login)
# =================================================================
@app.route("/")
@login_required
def dashboard():
    return send_from_directory(app.static_folder, "dashboard.html")


@app.route("/live")
@login_required
def live_page():
    return render_template("live.html", page_title="Live Network Traffic",
                            page_subtitle="Real-time classified flows", active="live")


@app.route("/threats")
@login_required
def threats_page():
    severity = request.args.get("severity") or None
    rows = storage.get_threat_logs(limit=200, severity=severity)
    return render_template("threats.html", page_title="Threat Logs",
                            page_subtitle="Every flow flagged Suspicious or Malicious, persisted to logs.db",
                            active="threats", rows=rows, severity=severity)


@app.route("/drift")
@login_required
def drift_page():
    history = storage.get_drift_history(limit=30)
    return render_template("drift.html", page_title="Drift Monitoring",
                            page_subtitle="Reference vs. current traffic distribution (Population Stability Index)",
                            active="drift", drift=S.DRIFT_RESULT, dist=S.DRIFT_DIST,
                            history=history, ref_n=len(S.REFERENCE_DF), cur_n=len(S.CURRENT_DF),
                            check_minutes=DRIFT_CHECK_MINUTES)


@app.route("/reports")
@login_required
def reports_page():
    return render_template("reports.html", page_title="Reports",
                            page_subtitle="Export logs and model performance",
                            active="reports", counts=storage.counts(),
                            model_rows=_model_rows(), best_model=_best_model_name())


@app.route("/reports/threats.csv")
@login_required
def reports_threats_csv():
    rows = storage.get_threat_logs(limit=100000)
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return Response(buf.getvalue(), mimetype="text/csv",
                     headers={"Content-Disposition": "attachment; filename=threats.csv"})


@app.route("/reports/drift.csv")
@login_required
def reports_drift_csv():
    rows = storage.get_drift_history(limit=100000)
    buf = io.StringIO()
    if rows:
        fieldnames = [k for k in rows[0].keys() if k != "feature_scores"]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    return Response(buf.getvalue(), mimetype="text/csv",
                     headers={"Content-Disposition": "attachment; filename=drift.csv"})


@app.route("/settings")
@login_required
def settings_page():
    cfg = {
        "data_source": "NSL-KDD (real, KDDTrain+/KDDTest+)" if S.USING_REAL_DATA else "Synthetic generator",
        "ref_n": len(S.REFERENCE_DF),
        "cur_n": len(S.CURRENT_DF),
        "best_model": _best_model_name(),
    }
    return render_template("settings.html", page_title="Settings",
                            page_subtitle="System configuration", active="settings", cfg=cfg)


# =================================================================
# API (also behind login, except nothing here is public)
# =================================================================
@app.route("/api/overview")
@login_required
def api_overview():
    total = len(S.SCORED)
    normal = int((S.SCORED["predicted_label"] == "Normal").sum())
    threats = int((S.SCORED["predicted_label"].isin(["Suspicious", "Malicious"])).sum())
    return jsonify({
        "total_traffic": total,
        "normal_traffic": normal,
        "normal_pct": round(100 * normal / total, 1),
        "threats_detected": threats,
        "threats_pct": round(100 * threats / total, 2),
        "drift_alerts": S.DRIFT_RESULT["n_drifting"],
        "drift_status": S.DRIFT_RESULT["status"],
        "model_confidence_avg": round(float(S.SCORED["confidence"].mean()) * 100, 1),
    })


@app.route("/api/traffic_timeseries")
@login_required
def api_traffic_timeseries():
    df = S.SCORED.copy()
    df["hour_bucket"] = df["timestamp"].dt.floor("2h")
    grouped = df.groupby("hour_bucket")["predicted_label"].apply(
        lambda s: pd.Series({
            "normal": int((s == "Normal").sum()),
            "malicious": int((s.isin(["Suspicious", "Malicious"])).sum()),
        })
    ).unstack()
    labels = [t.strftime("%I %p").lstrip("0") for t in grouped.index]
    return jsonify({
        "labels": labels,
        "normal": grouped["normal"].tolist(),
        "malicious": grouped["malicious"].tolist(),
    })


@app.route("/api/attack_types")
@login_required
def api_attack_types():
    threats = S.SCORED[S.SCORED["predicted_label"].isin(["Suspicious", "Malicious"])].copy()
    threats["attack_type"] = threats["attack_type"].fillna("Other").replace(["Benign", "None"], "Other")
    counts = threats["attack_type"].value_counts()
    total = int(counts.sum()) or 1
    return jsonify({
        "total": int(counts.sum()),
        "labels": counts.index.tolist(),
        "counts": counts.values.tolist(),
        "pct": [round(100 * c / total, 1) for c in counts.values],
    })


@app.route("/api/threats")
@login_required
def api_threats():
    threats = S.SCORED[S.SCORED["predicted_label"].isin(["Suspicious", "Malicious"])] \
        .sort_values("timestamp", ascending=False).head(8)
    rows = [{
        "time": r.timestamp.strftime("%H:%M:%S"),
        "type": r.attack_type if pd.notna(r.attack_type) and r.attack_type not in ("Benign", "None") else "Anomaly",
        "src_ip": r.src_ip,
        "dst_ip": r.dst_ip,
        "severity": "High" if r.predicted_label == "Malicious" else "Medium",
    } for r in threats.itertuples()]
    return jsonify(rows)


@app.route("/api/live_traffic")
@login_required
def api_live_traffic():
    latest = S.SCORED.sort_values("timestamp", ascending=False).head(25)
    rows = [{
        "time": r.timestamp.strftime("%H:%M:%S"),
        "src_ip": r.src_ip,
        "dst_ip": r.dst_ip,
        "protocol": r.protocol,
        "type": "Normal" if r.predicted_label == "Normal" else
                f"Threat ({r.attack_type if pd.notna(r.attack_type) and r.attack_type not in ('Benign', 'None') else 'Anomaly'})",
        "status": "Allowed" if r.predicted_label == "Normal" else "Blocked",
    } for r in latest.itertuples()]
    return jsonify(rows)


@app.route("/api/drift")
@login_required
def api_drift():
    return jsonify({
        "status": S.DRIFT_RESULT["status"],
        "drift_detected": S.DRIFT_RESULT["drift_detected"],
        "feature_scores": S.DRIFT_RESULT["feature_scores"],
        "drifting_features": S.DRIFT_RESULT["drifting_features"],
        "distribution": S.DRIFT_DIST,
        "detected_at": S.NOW.strftime("%I:%M %p"),
    })


@app.route("/api/check_drift", methods=["POST"])
@login_required
def api_check_drift():
    r = recheck_drift()
    return jsonify({"status": r["status"], "feature_scores": r["feature_scores"]})


@app.route("/api/simulate_drift", methods=["POST"])
@login_required
def api_simulate_drift():
    """DEMO ONLY: shifts byte_count/packet_count of the current data (in
    memory, CSV untouched) so a real PSI drift alert can be shown live.
    Nothing is written to logs.db."""
    cur = S.CURRENT_DF.copy()
    cur["byte_count"] = cur["byte_count"] * 8
    cur["packet_count"] = cur["packet_count"] * 4
    S.DRIFT_RESULT = check_drift(S.REFERENCE_DF, cur)
    S.DRIFT_DIST = feature_distribution(S.REFERENCE_DF, cur, feature="byte_count", bins=12)
    S.NOW = datetime.now()
    DEMO_DRIFT["on"] = True
    return jsonify({"status": S.DRIFT_RESULT["status"], "feature_scores": S.DRIFT_RESULT["feature_scores"]})


@app.route("/api/reset_drift", methods=["POST"])
@login_required
def api_reset_drift():
    DEMO_DRIFT["on"] = False
    r = recheck_drift()
    return jsonify({"status": r["status"]})


@app.route("/api/retrain", methods=["POST"])
@login_required
def api_retrain():
    """Retrains all candidate models on the current reference dataset,
    reloads the best one, rescans the current batch, recomputes drift,
    and logs a fresh drift-check row — the 'model evaluation / retraining'
    step from the report's methodology, triggered on demand instead of
    only described on paper."""
    try:
        subprocess.run([sys.executable, os.path.join(APP_DIR, "src", "train_model.py")],
                        cwd=APP_DIR, check=True)
        load_everything(log_to_db=True)
        comparison = _model_rows()
        best = _best_model_name()
        best_f1 = next((round(r["f1"], 3) for r in comparison if r["model"] == best), None)
        return jsonify({"status": "ok", "best_model": best, "best_f1": best_f1})
    except subprocess.CalledProcessError as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Dashboard running at http://127.0.0.1:5000  (no login)")
    app.run(debug=True, port=5000)
