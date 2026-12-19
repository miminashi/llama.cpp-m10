#!/usr/bin/env python3
"""Summarize remote_ab.sh output: per model/test, the per-GPU ratio B/A of llama-bench t/s.

Usage: ab_summarize.py <dir>
"""
import glob
import json
import os
import re
import statistics
import sys


def main():
    d = sys.argv[1]
    runs = {}  # (model, test) -> gpu -> {A: ts, B: ts}
    for f in glob.glob(os.path.join(d, '*.json')):
        m = re.match(r'(g\d+|q[\d]+)_([AB])_(.+)\.json$', os.path.basename(f))
        if not m:
            continue
        gpu, v, model = m.groups()
        try:
            data = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        for r in data:
            test = f"pp{r['n_prompt']}" if r['n_prompt'] else f"tg{r['n_gen']}"
            if r.get('n_depth'):
                test += f"@d{r['n_depth']}"
            if r.get('type_k', 'f16') != 'f16':
                test += f" kv={r['type_k']}"
            runs.setdefault((model, test), {}).setdefault(gpu, {})[v] = r['avg_ts']
    status = 'ABORTED' if os.path.exists(os.path.join(d, 'ABORTED')) else 'OK'
    print(f'status: {status}')
    print('| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for (model, test), per in sorted(runs.items()):
        pairs = [(x['A'], x['B']) for x in per.values() if 'A' in x and 'B' in x]
        if not pairs:
            continue
        ratios = [b / a for a, b in pairs]
        print(f'| {model} | {test} | {len(pairs)} | {statistics.median(a for a, _ in pairs):.2f} | '
              f'{statistics.median(b for _, b in pairs):.2f} | {(statistics.median(ratios) - 1) * 100:+.1f}% | '
              f'{(min(ratios) - 1) * 100:+.1f}% | {(max(ratios) - 1) * 100:+.1f}% |')
    print()
    print('per GPU B/A:')
    for (model, test), per in sorted(runs.items()):
        cells = ' '.join(f"{g}:{(x['B'] / x['A'] - 1) * 100:+.1f}%" for g, x in sorted(per.items()) if 'A' in x and 'B' in x)
        print(f'- {model} {test}: {cells}')


if __name__ == '__main__':
    main()
