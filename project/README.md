# AI-Powered Real-Time Cyber Threat Detection & Drift Monitoring System

A complete, working prototype of the system described in the FA-2 project
report — not a mockup. It trains an ML classifier on a **real published
intrusion-detection dataset (NSL-KDD)**, classifies traffic as
Normal/Suspicious/Malicious, continuously checks for data drift using the
Population Stability Index, persists every alert to a database, and serves
it all through a **login-protected, multi-page web dashboard** with a
working retrain button.

## Status: what's real here

| Area | Status |
|---|---|
| Dataset | **Real** — NSL-KDD (Tavallaee et al., IEEE CISDA 2009), not synthetic. `KDDTrain+` is the reference set, `KDDTest+` is the current/live set (see §5) |
| Model training | Real — Random Forest, XGBoost, Decision Tree, Logistic Regression actually trained & compared (`models/model_comparison.csv`) |
| Drift detection | Real — PSI computed between reference and current distributions, not hardcoded |
| Persistent logs | Real — every alert and drift check is written to `logs.db` (SQLite), not just held in memory |
| Dashboard pages | Real — Dashboard, Live Traffic, Threat Logs, Drift Monitoring, Reports, Settings are all functional, not placeholder links |
| Authentication | Real — session-based login gates every page and API route |
| Retraining | Real — a "Retrain now" button on the Settings page actually reruns training and hot-reloads the live model |
| Production server | Real — `wsgi.py` + waitress, no dev-server warning |
| Real packet capture | **Optional, separate script** (`src/live_capture.py`) — see §6. Off by default because it needs root/Administrator access to your network interface, which a classroom laptop / sandboxed demo usually won't have. |

## 1. Project structure

```
project/
├── app.py                      # Flask backend: routes, API, wiring everything together
├── wsgi.py                     # production entry point (waitress / gunicorn)
├── requirements.txt
├── logs.db                     # SQLite — created automatically on first run
├── data/
│   ├── nsl_kdd_train_raw.csv   # real NSL-KDD training data (reference set)
│   ├── nsl_kdd_test_raw.csv    # real NSL-KDD test data (current/live set)
│   ├── reference_dataset.csv   # derived: cleaned + relabelled reference data
│   └── current_dataset.csv     # derived: cleaned + relabelled current data
├── src/
│   ├── nsl_kdd_loader.py       # loads + relabels the real NSL-KDD files
│   ├── data_gen.py             # fallback synthetic generator (used only if NSL-KDD files are absent)
│   ├── preprocess.py           # cleaning, encoding, scaling (shared by train + detect)
│   ├── train_model.py          # trains & compares RF / XGBoost / Decision Tree / LogReg
│   ├── detect.py               # loads the trained model, classifies traffic
│   ├── drift_monitor.py        # PSI-based drift detection
│   ├── storage.py              # SQLite persistence for alerts + drift history
│   ├── auth.py                 # session-based login (Blueprint + login_required decorator)
│   └── live_capture.py         # OPTIONAL real packet capture via scapy (needs root)
├── models/                     # trained model, preprocessor, comparison table (pre-trained, ready to use)
├── static/
│   ├── dashboard.html          # main Dashboard page (Chart.js inlined, no CDN needed)
│   ├── style.css               # shared styling for the templated pages
│   └── chart.umd.js            # Chart.js, vendored locally
└── templates/                  # Flask/Jinja templates for the other pages
    ├── base.html                # shared sidebar/header layout + login-required pages extend this
    ├── live.html, threats.html, drift.html, reports.html, settings.html
```

## 2. Setup & run

```bash
cd project
pip install -r requirements.txt

python app.py
```

Open **http://127.0.0.1:5000** — you'll be redirected to `/login`.

**Default credentials:** `admin` / `admin123`
(override with the `DASHBOARD_USER` / `DASHBOARD_PASSWORD` environment
variables before starting the app).

On first run `app.py` automatically:
1. Loads the real NSL-KDD data from `data/*_raw.csv` (or generates synthetic
   data if those files are missing) into `reference_dataset.csv` / `current_dataset.csv`
2. Trains the model if `models/` is empty
3. Classifies the current batch, computes drift, logs both to `logs.db`
4. Serves the dashboard

Everything is cached after the first run — delete the derived CSVs,
`models/*.joblib`, or `logs.db` any time you want to force a clean rebuild.

### Production server (no dev-server warning)

```bash
waitress-serve --host=0.0.0.0 --port=5000 wsgi:app
# or simply:
python wsgi.py
```

## 3. Pages

| Page | What it does |
|---|---|
| **Dashboard** (`/`) | Overview: stat cards, traffic chart, attack-type donut, recent threats, live traffic, drift summary |
| **Live Traffic** (`/live`) | Full classified-flow table, auto-refreshes every 5s |
| **Threat Logs** (`/threats`) | Every logged alert from `logs.db`, filterable by severity |
| **Drift Monitoring** (`/drift`) | Current PSI per feature, reference-vs-current distribution chart, full drift-check history |
| **Reports** (`/reports`) | Download `threats.csv` / `drift.csv`, view model comparison table |
| **Settings** (`/settings`) | System configuration + **Retrain now** button |

## 4. API endpoints (all require a logged-in session)

| Endpoint | Returns |
|---|---|
| `GET /api/overview` | total traffic, normal/threat counts, drift status, avg model confidence |
| `GET /api/traffic_timeseries` | normal vs malicious counts bucketed by time, for the line chart |
| `GET /api/attack_types` | attack-type breakdown for the donut chart |
| `GET /api/threats` | most recent high/medium severity alerts |
| `GET /api/live_traffic` | latest classified flows (Allowed/Blocked) |
| `GET /api/drift` | per-feature PSI scores + reference-vs-current histogram |
| `POST /api/retrain` | retrains all candidate models, hot-reloads the best one, re-logs drift |

## 5. About the dataset — NSL-KDD

This project uses **NSL-KDD**, a real, peer-reviewed, widely-cited
intrusion-detection benchmark (Tavallaee, Bagheri, Lu & Ghorbani, *"A
Detailed Analysis of the KDD CUP 99 Data Set,"* IEEE CISDA 2009) — a
cleaned-up version of the original 1999 KDD Cup dataset, hosted by the
Canadian Institute for Cybersecurity.

The report names CIC-IDS2017 / UNSW-NB15 as candidate datasets; those are
real too, but are multi-gigabyte downloads from sites that aren't reachable
from every environment. NSL-KDD is the same style of benchmark (41
network-flow features, labelled attack records) at a size that is easy to
ship inside this project (`data/nsl_kdd_train_raw.csv` /
`nsl_kdd_test_raw.csv`, ~17 MB total), so the whole pipeline runs on real
data out of the box. `src/nsl_kdd_loader.py` documents exactly how it's
adapted to this project's schema, and swapping in CIC-IDS2017 / UNSW-NB15
later only means writing an equivalent loader with the same output columns
(`protocol, flag, duration, packet_count, byte_count, label, attack_type,
src_ip, dst_ip`) and pointing `train_model.py` at it.

`KDDTrain+` is used as the reference (training) set and `KDDTest+` as the
current (live) set — NSL-KDD's test set is well known for containing
attack subtypes absent from the training set, so any drift the dashboard
reports on this data is genuine, naturally occurring concept drift, not a
simulated one.

If the raw files are ever missing, `app.py` automatically falls back to
`src/data_gen.py`'s synthetic generator so the project still runs.

## 6. Real packet capture (optional)

`src/live_capture.py` sniffs actual packets from a real network interface
using `scapy`, aggregates them into flows with the same feature schema as
the rest of the project, and classifies them with the same trained model —
genuinely implemented, not just described. It's a separate script (not
wired into the web dashboard) because raw-socket access needs elevated
privileges:

```bash
pip install scapy
sudo python3 src/live_capture.py --duration 30 --log
```

`--log` appends any detected threats to the same `logs.db` the dashboard
reads, so a real capture session shows up in Threat Logs too. Without
root/Administrator access (e.g. most classroom laptops, this sandboxed
environment), the rest of the project is unaffected — the dashboard runs
on the NSL-KDD-based batches by default.

## 7. Retraining only (no dashboard)

```bash
python src/train_model.py
```

## 8. Checking drift only (no dashboard)

```bash
python src/drift_monitor.py
```

## 9. Notes

- `logs.db` is created empty on first run; every threat alert and drift
  check the app computes gets appended to it, so Threat Logs / Drift
  History / Reports fill up naturally as you use the dashboard or hit
  "Retrain now."
- `app.secret_key` is a random value generated per process by default —
  set `FLASK_SECRET_KEY` to a fixed value if you need sessions to survive
  a restart.
- This remains a project-report prototype, not a hardened production IDS:
  there's one shared login, no rate limiting, and no TLS termination
  configured — add those before exposing it beyond your own machine.
