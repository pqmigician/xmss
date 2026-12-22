#!/usr/bin/env python3
"""Renders tools/bench/results/results.jsonl as Markdown tables (stdout)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # workspace root (shared target/)
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "results.jsonl")
recs = [json.loads(l) for l in open(path) if l.strip()]

NAMES = {
    "fast-full": "xmss-signer (full cache)",
    "fast-balanced": "xmss-signer (balanced cache)",
    "fast": "xmss-signer",
    "pq-xmss": "pq-xmss 0.2",
    "oqs": "oqs-native-xmss 0.16 (liboqs port, BDS)",
    "ref": "XMSS reference C (xmss_core.c)",
    "ref-fast": "XMSS reference C (xmss_core_fast.c, BDS)",
}


def mib(b):
    return f"{b / 2**20:.1f}"


def us(x):
    if x >= 10000:
        return f"{x / 1000:,.1f} ms"
    return f"{x:,.1f} µs"


def keygen(s):
    return f"{s * 1000:,.1f} ms" if s < 1 else f"{s:,.2f} s"


single = [r for r in recs if r.get("threads", 1) == 1 and r["impl"] != "fast-mt" and "error" not in r]
sets = []
for r in single:
    if r["params"] not in sets:
        sets.append(r["params"])

for p in sets:
    rows = [r for r in single if r["params"] == p]
    base_sign = next((r["sign_mean_us"] for r in rows if r["impl"] == "fast-full"), None)
    base_ver = next((r["verify_mean_us"] for r in rows if r["impl"] == "fast-full"), None)
    print(f"\n#### {p}\n")
    print("| implementation | keygen | sign (mean) | sign p99 / max | verify (mean) | peak heap (MiB) | peak RSS (MiB) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        rel_s = f" ({r['sign_mean_us'] / base_sign:,.0f}×)" if base_sign and r["impl"] != "fast-full" else ""
        rel_v = f" ({r['verify_mean_us'] / base_ver:,.1f}×)" if base_ver and r["impl"] != "fast-full" else ""
        print(
            f"| {NAMES.get(r['impl'], r['impl'])} | {keygen(r['keygen_s'])} | {us(r['sign_mean_us'])}{rel_s} "
            f"| {us(r['sign_p99_us'])} / {us(r['sign_max_us'])} | {us(r['verify_mean_us'])}{rel_v} "
            f"| {mib(r['peak_heap_bytes']) if 'peak_heap_bytes' in r else 'n/a'} | {mib(r['peak_rss_bytes'])} |"
        )

mt = [r for r in recs if r["impl"] == "fast-mt"]
if mt:
    print("\n#### Multi-threaded signing, one shared key\n")
    print("| parameter set | threads | signatures/s | speed-up | mean latency |")
    print("|---|---:|---:|---:|---:|")
    for p in dict.fromkeys(r["params"] for r in mt):
        rows = [r for r in mt if r["params"] == p]
        one = next(r["sign_throughput_per_s"] for r in rows if r["threads"] == 1)
        for r in rows:
            print(
                f"| {p} | {r['threads']} | {r['sign_throughput_per_s']:,.0f} | "
                f"{r['sign_throughput_per_s'] / one:.1f}× | {us(r['sign_mean_us'])} |"
            )
