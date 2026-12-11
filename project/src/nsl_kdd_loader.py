"""
nsl_kdd_loader.py
------------------
Loads the REAL NSL-KDD intrusion-detection benchmark (Tavallaee, Bagheri,
Lu & Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set," IEEE
CISDA 2009 — a refined version of the original KDD Cup 1999 dataset,
hosted by the Canadian Institute for Cybersecurity) and adapts it to this
project's internal schema: protocol, flag, duration, packet_count,
byte_count, label (Normal/Suspicious/Malicious), attack_type, src_ip, dst_ip.

Why this makes a good drift demo:
KDDTrain+ is used as the REFERENCE (training) set, and KDDTest+ is used
as the CURRENT (live) set. NSL-KDD's test set is well known for containing
attack subtypes that never appear anywhere in the training set, so the
"drift" the dashboard reports here is genuine, naturally occurring concept
drift from a real published dataset — not an injected simulation.

Raw files expected in data/: nsl_kdd_train_raw.csv, nsl_kdd_test_raw.csv
(headerless, standard 41-feature + label + difficulty KDD format).
Source: https://raw.githubusercontent.com/defcom17/NSL_KDD
"""
import os
import numpy as np
import pandas as pd

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

# Standard NSL-KDD attack taxonomy (23 attack types -> 4 families)
DOS = {"neptune", "smurf", "back", "land", "pod", "teardrop", "apache2",
       "udpstorm", "processtable", "mailbomb"}
PROBE = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}
R2L = {"guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
       "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
       "httptunnel", "sendmail", "named"}
U2R = {"buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack",
       "xterm", "worm"}


def _category(raw_label: str):
    """Map a raw NSL-KDD attack name to (severity, attack_type)."""
    if raw_label == "normal":
        return "Normal", "None"
    if raw_label in DOS:
        return "Malicious", "DoS"
    if raw_label in PROBE:
        return "Suspicious", "PortScan"
    if raw_label in R2L:
        return "Malicious", "BruteForce"
    if raw_label in U2R:
        return "Malicious", "Other"
    return "Suspicious", "Other"  # any attack name not in the known lists


def _adapt(raw_path, seed=42, sample_n=None):
    df = pd.read_csv(raw_path, header=None, names=COLUMNS)
    if sample_n is not None and sample_n < len(df):
        df = df.sample(n=sample_n, random_state=seed).reset_index(drop=True)

    cats = df["label"].apply(_category)
    out = pd.DataFrame({
        "protocol": df["protocol_type"].str.upper(),
        "flag": df["flag"],
        "duration": df["duration"].astype(float),
        # NSL-KDD has no raw packet count; "count" (# connections to the
        # same host in the last 2s) is the closest volume/rate proxy.
        "packet_count": df["count"].astype(int),
        "byte_count": (df["src_bytes"] + df["dst_bytes"]).astype(float),
        "label": [c[0] for c in cats],
        "attack_type": [c[1] for c in cats],
    })

    # NSL-KDD does not include IP addresses (connection records are
    # anonymized/aggregated) -> synthesize plausible ones for the dashboard.
    rng = np.random.default_rng(seed)
    out["src_ip"] = [
        f"192.168.{rng.integers(1, 5)}.{rng.integers(2, 254)}" if lbl == "Normal"
        else f"{rng.integers(1, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"
        for lbl in out["label"]
    ]
    out["dst_ip"] = [f"192.168.1.{rng.integers(2, 254)}" for _ in range(len(out))]

    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def available(data_dir):
    return (os.path.exists(os.path.join(data_dir, "nsl_kdd_train_raw.csv")) and
            os.path.exists(os.path.join(data_dir, "nsl_kdd_test_raw.csv")))


def load_reference(data_dir, sample_n=12000, seed=42):
    """KDDTrain+ -> reference / training distribution."""
    return _adapt(os.path.join(data_dir, "nsl_kdd_train_raw.csv"), seed=seed, sample_n=sample_n)


def load_current(data_dir, sample_n=4000, seed=123):
    """KDDTest+ -> current / live distribution (contains attack subtypes
    the model never saw during training -> genuine, real-world drift)."""
    return _adapt(os.path.join(data_dir, "nsl_kdd_test_raw.csv"), seed=seed, sample_n=sample_n)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(here), "data")
    ref = load_reference(data_dir)
    cur = load_current(data_dir)
    ref.to_csv(os.path.join(data_dir, "reference_dataset.csv"), index=False)
    cur.to_csv(os.path.join(data_dir, "current_dataset.csv"), index=False)
    print("Reference (NSL-KDD KDDTrain+):", ref.shape)
    print(ref["label"].value_counts())
    print("\nCurrent (NSL-KDD KDDTest+):", cur.shape)
    print(cur["label"].value_counts())
    print("\nAttack types seen only in the test set (genuine novel drift):")
    train_types = set(ref["attack_type"].unique())
    test_types = set(cur["attack_type"].unique())
    print(test_types - train_types or "(none at the family level; novelty is within sub-types)")
