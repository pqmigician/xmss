#!/usr/bin/env python3
"""Runs the benchmark matrix, one process per (implementation, parameter set),
and writes tools/bench/results/results.jsonl plus a Markdown summary.

Usage: tools/bench/run_benchmarks.py [--quick] [--only IMPL[,IMPL...]]
       (build first: cargo build --release -p xmss-bench; and optionally the C
        reference with tools/reference/build.sh)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # workspace root (shared target/)
BIN = os.path.join(ROOT, "target", "release", "xmss-bench")
REF_BIN = os.path.join(ROOT, "target", "refbench")
REF_FAST_BIN = os.path.join(ROOT, "target", "refbench_fast")
OUT = os.path.join(HERE, "results")

quick = "--quick" in sys.argv
only = None
if "--only" in sys.argv:
    only = set(sys.argv[sys.argv.index("--only") + 1].split(","))

# Signatures per run: enough to cross at least one bottom-tree boundary for
# XMSS^MT with h' = 10 for the fast implementations.
FAST_SIGS = 300 if quick else 3000
SLOW_SIGS = 100 if quick else 300
VERIFIES = 200 if quick else 1000
# xmss_core.c rebuilds every subtree for each signature: ~0.6 s per tree of height 10.
REF_SIGS = 5 if quick else 20

SETS = [
    "XMSS-SHA2_10_256",
    "XMSS-SHA2_10_512",
    "XMSS-SHAKE_10_256",
    "XMSS-SHAKE_10_512",
    "XMSS-SHA2_16_256",
    "XMSSMT-SHA2_20/2_256",
    "XMSSMT-SHA2_40/4_256",
    "XMSSMT-SHA2_60/6_256",
    "XMSSMT-SHA2_60/12_256",
    "XMSSMT-SHAKE_20/2_256",
]

IMPLS = ["fast-full", "fast-balanced", "pq-xmss", "oqs", "ref", "ref-fast"]


def run(impl, params, sigs, verifies, threads=1):
    if impl in ("ref", "ref-fast"):
        binary = REF_BIN if impl == "ref" else REF_FAST_BIN
        if not os.path.exists(binary):
            return None
        cmd = [binary, params, str(sigs), str(verifies)]
    else:
        cmd = [BIN, "bench", impl, params, "--sigs", str(sigs), "--verifies", str(verifies),
               "--threads", str(threads)]
    print(" ".join(cmd), file=sys.stderr, flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    rec = json.loads(out)
    print("   ", out, file=sys.stderr, flush=True)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    records = []
    for params in SETS:
        for impl in IMPLS:
            if only and impl not in only:
                continue
            slow = impl in ("pq-xmss", "oqs", "ref", "ref-fast")
            if impl == "ref" and params.startswith("XMSS-") and "_16_" in params:
                continue  # 2^16 leaves per signature: minutes per signature
            sigs = SLOW_SIGS if slow else FAST_SIGS
            if impl == "ref":
                sigs = REF_SIGS
            rec = run(impl, params, sigs, VERIFIES)
            if rec:
                records.append(rec)

    # Multi-threaded signing throughput on one shared key.
    if not only or "fast-mt" in only:
        for params in ["XMSS-SHA2_16_256", "XMSSMT-SHA2_20/2_256"]:
            for threads in [1, 2, 4, 8, 14]:
                n = 4000 if quick else 40000
                rec = run("fast-mt", params, n, 0, threads)
                records.append(rec)

    path = os.path.join(OUT, os.environ.get("RESULTS_FILE", "results.jsonl"))
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
