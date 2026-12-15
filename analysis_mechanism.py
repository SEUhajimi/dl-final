"""Mechanism check for the E3 methods: is the final network a Fourier-circuit solution?

For every E3 member (final weights) computes
  * embedding spectrum concentration (# freqs for 90% of embedding energy),
  * logit spectrum concentration: share of centred logit energy on the top-5 (a+b)-frequencies,
  * restricted loss (test) and excluded loss (train) using the top-5 logit frequencies.
Writes runs/E3/mechanism.json and prints a table.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from grok.metrics import embedding_freq_energy, n_key_freqs
from grok.model import ModelCfg
from grok.progress import logit_freq_energy, progress_measures
from grok.results import load_members


def stack(ws):
    return {k: torch.stack([w[k] for w in ws]) for k in ws[0]}


def main(exp="E3", group="methods", topk=5):
    rs = load_members(f"runs/{exp}", group)
    cfg = ModelCfg(**rs[0]["group"]["model"])
    out = []
    for r in rs:
        w = torch.load(Path(f"runs/{exp}/{group}/members/{r['name']}.pt"))
        P = stack([w])
        le = logit_freq_energy(P, cfg)[0]
        top = torch.argsort(le, descending=True)[:topk]
        keys = [int(k) + 1 for k in top]
        ds = r["member"].get("data_seed")
        pm = progress_measures(P, cfg, [r["member"]["seed"] if ds is None else ds], [keys], r["group"]["frac"])
        out.append(dict(name=r["name"], emb_key_freqs=int(n_key_freqs(embedding_freq_energy(P, cfg.p))[0]),
                        logit_top5_share=float(le[top].sum()), logit_top_freqs=keys,
                        restricted_test_loss=float(pm["restricted_test_loss"][0]),
                        excluded_train_loss=float(pm["excluded_train_loss"][0]),
                        test_loss=float(pm["test_loss"][0]), test_acc=r["final"]["test_acc"],
                        wnorm=r["final"]["wnorm"]))
    Path(f"runs/{exp}/mechanism.json").write_text(json.dumps(out, indent=1))
    by = defaultdict(list)
    for o in out:
        by[o["name"].rsplit("_s", 1)[0]].append(o)
    print(f"{'method':14s} {'test acc':>8s} {'norm':>6s} {'emb#f':>6s} {'logit top5':>10s} {'restr.L':>8s} {'excl.L':>8s}")
    for m, v in by.items():
        f = lambda k: np.mean([o[k] for o in v])
        print(f"{m:14s} {f('test_acc'):8.3f} {f('wnorm'):6.1f} {f('emb_key_freqs'):6.1f} {f('logit_top5_share'):10.3f} "
              f"{np.median([o['restricted_test_loss'] for o in v]):8.3g} {np.median([o['excluded_train_loss'] for o in v]):8.3g}")
    for o in out:
        print(f"  {o['name']:18s} acc {o['test_acc']:.3f} logit top5 {o['logit_top5_share']:.3f} freqs {o['logit_top_freqs']}"
              f" restricted {o['restricted_test_loss']:.3g} excluded {o['excluded_train_loss']:.3g}")


if __name__ == "__main__":
    main()
    overlap()


def overlap(exp="E3", ref="adamw_wd1"):
    """Jaccard overlap of the top-5 logit frequencies with the reference method, same seed."""
    out = json.loads(Path(f"runs/{exp}/mechanism.json").read_text())
    d = {o["name"]: set(o["logit_top_freqs"]) for o in out}
    methods = sorted({n.rsplit("_s", 1)[0] for n in d})
    rng = np.random.default_rng(0)
    def jac(a, b):
        return len(a & b) / len(a | b)
    chance = np.mean([jac(set(rng.choice(56, 5, replace=False)), set(rng.choice(56, 5, replace=False)))
                      for _ in range(20000)])
    print(f"Jaccard(top-5 logit freqs, {ref} same seed); chance ~ {chance:.3f}")
    res = {}
    for m in methods:
        js = []
        for n, s in d.items():
            if n.rsplit("_s", 1)[0] == m:
                r = d[f"{ref}_s{n.rsplit('_s', 1)[1]}"]
                js.append(len(s & r) / len(s | r))
        res[m] = js
        print(f"  {m:14s} {np.round(js, 2)} mean {np.mean(js):.2f}")
    return res


def init_vs_data(exp="E6", group="init_x_data"):
    """Pairwise Jaccard of top-5 logit frequencies, split by shared init seed / shared data seed."""
    out = json.loads(Path(f"runs/{exp}/mechanism.json").read_text())
    import re
    items = []
    for o in out:
        i, d = map(int, re.match(r"i(\d+)_d(\d+)", o["name"]).groups())
        items.append((i, d, set(o["logit_top_freqs"]), o["test_acc"]))
    cats = defaultdict(list)
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            (i1, d1, s1, _), (i2, d2, s2, _) = items[a], items[b]
            key = ("same init" if i1 == i2 else "diff init") + ", " + ("same data" if d1 == d2 else "diff data")
            cats[key].append(len(s1 & s2) / len(s1 | s2))
    print(f"{exp}: Jaccard of top-5 logit frequencies between pairs of runs (chance ~0.05)")
    res = {}
    for k in ("same init, diff data", "diff init, same data", "diff init, diff data"):
        v = np.array(cats[k])
        res[k] = v.tolist()
        print(f"  {k:22s} mean {v.mean():.2f} ± {v.std(ddof=1) / np.sqrt(len(v)):.2f} (SE)  n={len(v)}")
    Path(f"runs/{exp}/init_vs_data.json").write_text(json.dumps(res))
    for i, d, s, acc in items:
        print(f"  i{i} d{d}: {sorted(s)} acc {acc:.3f}")
    return res
