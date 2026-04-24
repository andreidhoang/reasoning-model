"""
Diff two benchmark JSON reports cell-by-cell. Useful for: did this kernel /
config / dtype change actually help?

Usage:
    python -m reasoning_model.cli.compare before.json after.json
"""

import argparse
import json
import sys


def fmt(x, p=2):
    if x is None: return "  -  "
    return f"{x:.{p}f}"


def fmt_delta(b, a, p=2, pct=False, lower_is_better=False):
    if b is None or a is None:
        return "  -  "
    delta = a - b
    if pct:
        if abs(b) < 1e-9: return "  -  "
        delta = delta / b * 100.0
        # Color hint via prefix character
        sign = "+" if delta > 0 else ""
        good = (delta < 0) if lower_is_better else (delta > 0)
        marker = "↑" if delta > 0 else "↓"
        return f"{sign}{delta:.1f}% {marker}{'!' if good else ''}"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.{p}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    args = p.parse_args()

    a = json.load(open(args.before))
    b = json.load(open(args.after))

    print(f"BEFORE: {a['model_name']} on {a['gpu_name']}")
    print(f"AFTER:  {b['model_name']} on {b['gpu_name']}\n")

    # Index by (L_p, L_g, B)
    a_cells = {(t["prompt_len"], t["gen_len"], t["batch_size"]): t for t in a["trials"]}
    b_cells = {(t["prompt_len"], t["gen_len"], t["batch_size"]): t for t in b["trials"]}
    keys = sorted(set(a_cells) & set(b_cells))

    bar = "─" * 110
    print(bar)
    hdr = f"{'L_p':>5} {'L_g':>4} {'B':>3} │ {'tok/s before':>12} {'after':>12} {'Δ':>10} │ {'MBU% before':>11} {'after':>11} {'Δ':>10}"
    print(hdr)
    print(bar)
    for k in keys:
        ac, bc = a_cells[k], b_cells[k]
        b_tps, a_tps = ac["decode_throughput"], bc["decode_throughput"]
        b_mbu, a_mbu = ac["mbu_decode"], bc["mbu_decode"]
        speedup = a_tps / b_tps if b_tps else None
        speedup_s = f"{speedup:.2f}×" if speedup else "  - "
        mbu_d = fmt_delta(
            b_mbu * 100 if b_mbu is not None else None,
            a_mbu * 100 if a_mbu is not None else None,
        )
        print(f"{k[0]:>5} {k[1]:>4} {k[2]:>3} │ "
              f"{fmt(b_tps, 1):>12} {fmt(a_tps, 1):>12} {speedup_s:>10} │ "
              f"{fmt(b_mbu*100 if b_mbu else None, 2):>11} {fmt(a_mbu*100 if a_mbu else None, 2):>11} {mbu_d:>10}")
    print(bar)


if __name__ == "__main__":
    main()
