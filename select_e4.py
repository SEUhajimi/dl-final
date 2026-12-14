"""Pick Grokfast (alpha, lambda) and the norm-constraint ratio from E4 using VALIDATION only.

Criterion: smallest mean (over seeds) step at which val acc first reaches 95% (never -> cap),
ties broken by mean final val acc. Writes configs/e3_choice.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from grok.results import censored, load_members


def main():
    rs = load_members("runs/E4")
    if Path("runs/E4b").exists():  # optional grid extension (larger Grokfast lambda)
        rs += load_members("runs/E4b")
    if Path("runs/E4c").exists():  # optional grid extension (norm-constraint ratio)
        rs += load_members("runs/E4c")
    table = defaultdict(list)
    for r in rs:
        key = r["name"].rsplit("_s", 1)[0]
        table[key].append((censored(r["t_grok_val"], r["group"]["steps"] + 1), r["final"]["val_acc"]))
    rows = sorted(((np.mean([t for t, _ in v]), -np.mean([a for _, a in v]), k, len(v)) for k, v in table.items()))
    print(f"{'config':24s} {'mean t_grok(val)':>16s} {'final val acc':>14s}  n")
    for t, na, k, n in rows:
        print(f"{k:24s} {t:16.0f} {-na:14.4f}  {n}")
    best_gf = next(k for _, _, k, _ in rows if k.startswith("gf_"))
    best_nc = next(k for _, _, k, _ in rows if k.startswith("nc_"))
    a, l = best_gf[len("gf_a"):].split("_l")
    choice = dict(gf_alpha=float(a), gf_lamb=float(l), norm_ratio=float(best_nc[len("nc_r"):]),
                  selected_from="runs/E4 + runs/E4b (validation accuracy only)", gf_key=best_gf, nc_key=best_nc)
    Path("configs").mkdir(exist_ok=True)
    Path("configs/e3_choice.json").write_text(json.dumps(choice, indent=1))
    print("->", choice)


if __name__ == "__main__":
    main()
