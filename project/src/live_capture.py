"""
live_capture.py
----------------
OPTIONAL real packet capture, using scapy to sniff actual network
interface traffic and feed it through the SAME trained model used
everywhere else in this project (detect.classify_batch).

Why this is separate from app.py / detect.py:
Capturing real packets requires raw-socket access (root/Administrator
privileges on the machine it runs on) and an actual network interface
to listen on. Neither is available inside a sandboxed demo environment
(or most classroom/viva laptops without admin rights), so the dashboard
itself runs on CSV-based batches (NSL-KDD / synthetic) by default. This
module exists so the real-time piece is genuinely implemented and
runnable — not just described in the report — on any machine where you
can grant the required permissions.

How it works:
  - sniffs live packets for a short window using scapy
  - aggregates them into flow-level records with the SAME feature
    schema as the rest of the pipeline (protocol, flag, duration,
    packet_count, byte_count)
  - runs them through the trained model + preprocessor
  - prints a live Normal / Suspicious / Malicious verdict per flow,
    and (optionally) appends them to the same logs.db used by the
    dashboard, so a real capture session shows up in Threat Logs too

Run (requires elevated privileges):
    sudo python3 src/live_capture.py                 # auto-picks default interface
    sudo python3 src/live_capture.py --iface eth0     # specific interface
    sudo python3 src/live_capture.py --duration 30    # capture window in seconds

If scapy/root access isn't available, the rest of the project (dashboard,
API, Threat Logs, Drift Monitoring) works exactly the same using the
CSV-based "current" batch — this module only replaces where that batch
comes from.
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

sys.path.append(os.path.dirname(__file__))

try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP
    HAS_SCAPY = True
except Exception:
    HAS_SCAPY = False

import pandas as pd
from detect import classify_batch, load_artifacts
import storage


def _flag_for(pkt):
    if pkt.haslayer(TCP):
        f = pkt[TCP].flags
        if f & 0x02 and f & 0x10:
            return "SF"
        if f & 0x02:
            return "S0"
        if f & 0x04:
            return "REJ"
        return "RSTO"
    return "SF"


def _protocol_for(pkt):
    if pkt.haslayer(TCP):
        return "TCP"
    if pkt.haslayer(UDP):
        return "UDP"
    if pkt.haslayer(ICMP):
        return "ICMP"
    return "TCP"


class FlowAggregator:
    """Groups raw packets into (src_ip, dst_ip, protocol) flows and
    computes the same features the model was trained on."""

    def __init__(self):
        self.flows = defaultdict(lambda: {
            "first_ts": None, "last_ts": None, "packet_count": 0,
            "byte_count": 0, "flags": [],
        })

    def add(self, pkt):
        if not pkt.haslayer(IP):
            return
        proto = _protocol_for(pkt)
        key = (pkt[IP].src, pkt[IP].dst, proto)
        f = self.flows[key]
        ts = float(pkt.time)
        f["first_ts"] = ts if f["first_ts"] is None else min(f["first_ts"], ts)
        f["last_ts"] = ts if f["last_ts"] is None else max(f["last_ts"], ts)
        f["packet_count"] += 1
        f["byte_count"] += len(pkt)
        f["flags"].append(_flag_for(pkt))
        f["protocol"] = proto

    def to_dataframe(self):
        rows = []
        for (src, dst, proto), f in self.flows.items():
            rows.append({
                "src_ip": src, "dst_ip": dst, "protocol": proto,
                "flag": max(set(f["flags"]), key=f["flags"].count) if f["flags"] else "SF",
                "duration": round((f["last_ts"] - f["first_ts"]), 3) if f["first_ts"] else 0.0,
                "packet_count": f["packet_count"],
                "byte_count": f["byte_count"],
            })
        return pd.DataFrame(rows)


def capture_and_classify(iface=None, duration=20, log_to_db=False):
    if not HAS_SCAPY:
        raise RuntimeError(
            "scapy is not installed. Run: pip install scapy "
            "(and run this script with sudo/Administrator for raw-socket access)."
        )

    agg = FlowAggregator()
    print(f"Sniffing on {iface or 'default interface'} for {duration}s "
          f"(Ctrl+C to stop early)... requires root/Administrator.")
    try:
        sniff(iface=iface, timeout=duration, prn=agg.add, store=False)
    except PermissionError:
        print("Permission denied — raw packet capture needs root/Administrator "
              "privileges. Re-run with sudo (Linux/macOS) or as Administrator (Windows).")
        return None

    df = agg.to_dataframe()
    if df.empty:
        print("No IP packets captured in this window (try a longer --duration "
              "or generate some traffic, e.g. browse the web, during capture).")
        return df

    model, prep = load_artifacts()
    scored = classify_batch(df, model=model, prep_artifact=prep)
    scored["timestamp"] = pd.Timestamp.now()
    scored["attack_type"] = None  # unknown for real captured traffic

    print(f"\nClassified {len(scored)} live flows:")
    print(scored[["src_ip", "dst_ip", "protocol", "packet_count", "byte_count",
                   "predicted_label", "confidence"]].to_string(index=False))

    if log_to_db:
        n = storage.log_threats(scored)
        print(f"\nLogged {n} Suspicious/Malicious flows to logs.db")

    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture real live network traffic and classify it.")
    parser.add_argument("--iface", default=None, help="Network interface to sniff (default: scapy's default)")
    parser.add_argument("--duration", type=int, default=20, help="Capture window in seconds")
    parser.add_argument("--log", action="store_true", help="Also write detected threats to logs.db")
    args = parser.parse_args()

    storage.init_db()
    capture_and_classify(iface=args.iface, duration=args.duration, log_to_db=args.log)
