"""
data_gen.py
-----------
Generates synthetic network-flow data that mimics the structure of
benchmark intrusion-detection datasets (CIC-IDS2017 / UNSW-NB15):
protocol, duration, packet/byte counts, connection flag, etc.

This lets the whole pipeline (preprocessing -> training -> detection ->
drift monitoring -> dashboard) run end-to-end without needing to
download the multi-GB real datasets. Swap `generate_dataset()` for a
real CSV loader when real data is available (see README).

Two modes:
  drift=False -> "reference" distribution (what the model is trained on)
  drift=True  -> "current" distribution with shifted packet/byte/duration
                 stats, simulating real-world concept drift.
"""
import numpy as np
import pandas as pd

PROTOCOLS = ["TCP", "UDP", "ICMP"]
FLAGS = ["SF", "S0", "REJ", "RSTR"]
ATTACK_TYPES = ["DoS", "PortScan", "BruteForce", "Other"]


def _rand_ip(rng):
    return ".".join(str(rng.integers(1, 255)) for _ in range(4))


def generate_dataset(n=6000, drift=False, attack_ratio=0.06, seed=42):
    """Generate a synthetic labeled network-flow dataset.

    Returns a DataFrame with columns:
      protocol, flag, duration, packet_count, byte_count,
      src_ip, dst_ip, label (Normal/Suspicious/Malicious),
      attack_type (only set when label != Normal)
    """
    rng = np.random.default_rng(seed)
    n_attack = int(n * attack_ratio)
    n_normal = n - n_attack

    # --- Normal traffic ---
    dur_shift = 1.6 if drift else 1.0
    size_shift = 1.8 if drift else 1.0

    normal_duration = rng.gamma(shape=2.0, scale=0.8 * dur_shift, size=n_normal)
    normal_packets = rng.poisson(lam=18 * size_shift, size=n_normal) + 1
    normal_bytes = (normal_packets * rng.normal(520 * size_shift, 90, size=n_normal)).clip(min=40)
    normal_protocol = rng.choice(PROTOCOLS, size=n_normal, p=[0.75, 0.2, 0.05])
    normal_flag = rng.choice(FLAGS, size=n_normal, p=[0.82, 0.08, 0.06, 0.04])

    df_normal = pd.DataFrame({
        "protocol": normal_protocol,
        "flag": normal_flag,
        "duration": normal_duration,
        "packet_count": normal_packets,
        "byte_count": normal_bytes,
        "label": "Normal",
        "attack_type": "Benign",
    })

    # --- Attack traffic (3 families + "Other") ---
    attack_type_choice = rng.choice(ATTACK_TYPES, size=n_attack, p=[0.47, 0.30, 0.17, 0.06])
    atk_duration = np.empty(n_attack)
    atk_packets = np.empty(n_attack)
    atk_bytes = np.empty(n_attack)
    atk_protocol = np.empty(n_attack, dtype=object)
    atk_flag = np.empty(n_attack, dtype=object)

    for i, atype in enumerate(attack_type_choice):
        if atype == "DoS":
            atk_duration[i] = rng.exponential(0.15)
            atk_packets[i] = rng.poisson(140) + 10
            atk_bytes[i] = atk_packets[i] * rng.normal(60, 15)
            atk_protocol[i] = rng.choice(["TCP", "UDP"], p=[0.7, 0.3])
            atk_flag[i] = rng.choice(["S0", "REJ"], p=[0.8, 0.2])
        elif atype == "PortScan":
            atk_duration[i] = rng.exponential(0.05)
            atk_packets[i] = rng.poisson(3) + 1
            atk_bytes[i] = atk_packets[i] * rng.normal(44, 8)
            atk_protocol[i] = "TCP"
            atk_flag[i] = rng.choice(["S0", "REJ"], p=[0.6, 0.4])
        elif atype == "BruteForce":
            atk_duration[i] = rng.gamma(1.5, 0.3)
            atk_packets[i] = rng.poisson(25) + 4
            atk_bytes[i] = atk_packets[i] * rng.normal(310, 50)
            atk_protocol[i] = "TCP"
            atk_flag[i] = rng.choice(["SF", "RSTR"], p=[0.5, 0.5])
        else:  # Other
            atk_duration[i] = rng.gamma(2.0, 1.0)
            atk_packets[i] = rng.poisson(20) + 2
            atk_bytes[i] = atk_packets[i] * rng.normal(400, 100)
            atk_protocol[i] = rng.choice(PROTOCOLS)
            atk_flag[i] = rng.choice(FLAGS)

    severity = rng.choice(["Suspicious", "Malicious"], size=n_attack, p=[0.3, 0.7])

    df_attack = pd.DataFrame({
        "protocol": atk_protocol,
        "flag": atk_flag,
        "duration": np.abs(atk_duration),
        "packet_count": np.abs(atk_packets).astype(int),
        "byte_count": np.abs(atk_bytes),
        "label": severity,
        "attack_type": attack_type_choice,
    })

    df = pd.concat([df_normal, df_attack], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # synthetic metadata (not used by the model, only for the dashboard feed)
    df["src_ip"] = [_rand_ip(rng) for _ in range(len(df))]
    df["dst_ip"] = ["192.168.1." + str(rng.integers(5, 60)) for _ in range(len(df))]

    return df


if __name__ == "__main__":
    ref = generate_dataset(n=6000, drift=False, seed=42)
    cur = generate_dataset(n=2500, drift=True, seed=123)
    ref.to_csv("data/reference_dataset.csv", index=False)
    cur.to_csv("data/current_dataset.csv", index=False)
    print("Reference dataset:", ref.shape, "-> data/reference_dataset.csv")
    print("Current dataset:  ", cur.shape, "-> data/current_dataset.csv")
    print(ref["label"].value_counts())
