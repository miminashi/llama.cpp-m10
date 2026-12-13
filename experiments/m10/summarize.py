#!/usr/bin/env python3
# Summarize one result dir, or compare two: summarize.py <dir> [<base_dir>]
import glob
import json
import os
import re
import sys

PERF_RE = re.compile(r"^\s+(\S+\(.*\)):\s+\d+ runs -\s+([\d.]+) us/run")


def load(d):
    res = {}
    for f in sorted(glob.glob(os.path.join(d, "bench*.json"))):
        try:
            rows = json.load(open(f))
        except (ValueError, OSError):
            continue
        tag = os.path.basename(f)[:-5]
        for r in rows:
            test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            res[f"{tag} {test}"] = (r["avg_ts"], r["stddev_ts"], "t/s")
    for f in sorted(glob.glob(os.path.join(d, "perf_*.log"))):
        for line in open(f, errors="replace"):
            m = PERF_RE.match(line)
            if m:
                res[m.group(1)] = (float(m.group(2)), 0.0, "us")
    return res


def status(d):
    s = []
    for name in ("ABORTED", "TEST_FAILED"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            s.append(f"{name}: {open(p).read().strip()}")
    return s or ["OK"]


def main():
    d = sys.argv[1]
    cur = load(d)
    print(f"status: {'; '.join(status(d))}")
    if len(sys.argv) < 3:
        print("| key | value | unit |\n|---|---:|---|")
        for k, (v, sd, u) in cur.items():
            print(f"| {k} | {v:.2f} ± {sd:.2f} | {u} |" if u == "t/s" else f"| {k} | {v:.2f} | {u} |")
        return
    base = load(sys.argv[2])
    print("| key | base | new | change (+ = better) |\n|---|---:|---:|---:|")
    for k, (v, sd, u) in cur.items():
        if k not in base:
            continue
        b = base[k][0]
        gain = (v / b - 1) if u == "t/s" else (b / v - 1)
        print(f"| {k} | {b:.2f} | {v:.2f} | {gain*100:+.1f}% |")


if __name__ == "__main__":
    main()
