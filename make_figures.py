"""Figures for the report. python make_figures.py [E0 E1 ...] -> figures/*.pdf|png"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from grok.metrics import n_key_freqs  # noqa: E402
from grok.results import censored, load_members  # noqa: E402

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"train": "#1f4e79", "test": "#c0504d", "val": "#e3a33b", "norm": "#4d4d4d"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG / name)


def band(ax, x, ys, color, label):
    ys = np.asarray(ys)
    ax.plot(x, np.median(ys, 0), color=color, label=label, lw=1.4)
    ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=0.2, lw=0)


def fig_e0():
    rs = load_members("runs/E0")
    s = rs[0]["hist"]["step"]
    x = np.maximum(s, 1)
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.8))
    for split in ("train", "test"):
        band(axs[0], x, [r["hist"][f"{split}_acc"] for r in rs], C[split], split)
        band(axs[1], x, [r["hist"][f"{split}_loss"] for r in rs], C[split], split)
    band(axs[2], x, [r["hist"]["wnorm"] for r in rs], C["norm"], "total weight norm")
    for ax, t in zip(axs[:3], ("accuracy", "loss (log)", "total weight norm")):
        ax.set_xscale("log"); ax.set_xlabel("step"); ax.set_title(t)
    axs[1].set_yscale("log"); axs[0].legend(frameon=False)
    # key-frequency count over time
    fs = rs[0]["hist"]["f_step"]
    k = [n_key_freqs(_t(r["hist"]["f_energy"])).numpy() for r in rs]
    band(axs[3], np.maximum(fs, 1), k, "#6a3d9a", "")
    axs[3].set_xscale("log"); axs[3].set_xlabel("step"); axs[3].set_title("# key freqs (90% emb. energy)")
    for ax in axs:
        for r in rs:
            if r["t_grok"]:
                ax.axvline(r["t_grok"], color=C["test"], lw=0.5, alpha=0.4)
    save(fig, "e0_curves")

    # embedding spectrum at init / memorised / end for seed 0
    r = rs[0]
    fs, en = r["hist"]["f_step"], r["hist"]["f_energy"]
    picks = [0, r["t_mem"] or 1000, fs[-1]]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.3), sharey=True)
    for ax, st in zip(axs, picks):
        i = int(np.argmin(np.abs(fs - st)))
        ax.bar(np.arange(en.shape[1]), en[i], color="#6a3d9a", width=1.0)
        ax.set_title(f"step {fs[i]}"); ax.set_xlabel("frequency k")
    axs[0].set_ylabel("share of embedding energy")
    save(fig, "e0_spectrum")

    print("E0 summary (t_mem, t_grok@95%, t_grok@99%, final test acc, final norm, key freqs):")
    for r in rs:
        top = np.argsort(r["hist"]["f_energy"][-1])[::-1][:6]
        print(f"  {r['name']}: {r['t_mem']}, {r['t_grok']}, {r['t_grok99']}, {r['final']['test_acc']:.4f}, "
              f"{r['final']['wnorm']:.1f} (init {r['hist']['wnorm'][0]:.1f}), top freqs {sorted(top.tolist())}")


def _t(a):
    import torch
    return torch.as_tensor(a)




def fig_e0_progress():
    """Restricted / excluded loss over E0 checkpoints (computed on CPU, cached in runs/E0/base/progress.npz)."""
    import torch
    from grok.model import ModelCfg
    from grok.progress import progress_measures
    rs = load_members("runs/E0")
    cache = Path("runs/E0/base/progress.npz")
    if not cache.exists():
        ckpts = sorted(Path("runs/E0/base/ckpt").glob("step_*.pt"))
        keys = []
        for r in rs:  # key frequencies of the final model: smallest set holding 90% of embedding energy
            en = r["hist"]["f_energy"][-1]
            n = int(n_key_freqs(torch.as_tensor(en[None]))[0])
            keys.append([int(k) for k in np.argsort(en)[::-1][:n] if k > 0])
        steps, vals = [], defaultdict(list)
        for f in ckpts:
            c = torch.load(f)
            assert c["names"] == [r["name"] for r in rs]
            pm = progress_measures(c["params"], ModelCfg(), [r["member"]["seed"] for r in rs], keys, 0.3)
            steps.append(c["step"])
            for k, v in pm.items():
                vals[k].append(v.numpy())
        np.savez(cache, step=np.array(steps), keys=np.array([",".join(map(str, k)) for k in keys]),
                 **{k: np.stack(v, 1) for k, v in vals.items()})
    d = np.load(cache)
    x = np.maximum(d["step"], 1)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for k, col, lab in [("train_loss", C["train"], "train loss"), ("test_loss", C["test"], "test loss"),
                        ("restricted_test_loss", "#6a3d9a", "restricted loss (test)"),
                        ("excluded_train_loss", "#2ca02c", "excluded loss (train)")]:
        band(ax, x, d[k], col, lab)
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("step"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("progress measures (5 seeds)")
    save(fig, "e0_progress")
    print("key freqs:", list(d["keys"]))



LABEL = {"adamw_wd0": "AdamW\nwd=0", "adamw_wd1": "AdamW\nwd=1", "grokfast_wd1": "Grokfast\nwd=1",
         "grokfast_wd0": "Grokfast\nwd=0", "normcon_wd0": "norm\nr=0.8", "normcon_r0.85_wd0": "norm\nr=0.85",
         "normcon_r1_wd0": "norm\nr=1.0", "normcon_r1.2_wd0": "norm\nr=1.2",
         "d32_L1": "d=32", "d64_L1": "d=64", "d128_L1": "d=128", "d256_L1": "d=256", "d128_L2": "d=128\n2 layers"}


def lab(k, oneline=False):
    t = LABEL.get(k, k)
    return t.replace("\n", " ") if oneline else t


METHOD_ORDER = ["adamw_wd0", "adamw_wd1", "grokfast_wd1", "grokfast_wd0", "normcon_wd0",
                "normcon_r0.85_wd0", "normcon_r1_wd0", "normcon_r1.2_wd0"]
SIZE_ORDER = ["d32_L1", "d64_L1", "d128_L1", "d256_L1", "d128_L2"]


def _e3_runs():
    rs = load_members("runs/E3") + (load_members("runs/E3b") if Path("runs/E3b").exists() else [])
    return rs


def _ordered(keys, order):
    return [k for k in order if k in keys] + [k for k in keys if k not in order]


def _key(name):
    return name.rsplit("_s", 1)[0]


def _agg(rs, field="t_grok"):
    """config key -> list of censored step values (cap = steps budget + 1)."""
    out = defaultdict(list)
    for r in rs:
        out[_key(r["name"])].append(censored(r[field], r["group"]["steps"] + 1))
    return out


def fig_e4():
    rs = load_members("runs/E4") + (load_members("runs/E4b") if Path("runs/E4b").exists() else [])
    gf = [r for r in rs if r["name"].startswith("gf_")]
    a_vals = sorted({r["member"]["gf_alpha"] for r in gf})
    l_vals = sorted({r["member"]["gf_lamb"] for r in gf})
    M = np.full((len(a_vals), len(l_vals)), np.nan)
    for i, a in enumerate(a_vals):
        for j, l in enumerate(l_vals):
            ts = [censored(r["t_grok_val"], r["group"]["steps"] + 1) for r in gf
                  if r["member"]["gf_alpha"] == a and r["member"]["gf_lamb"] == l]
            if ts:
                M[i, j] = np.mean(ts)
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8))
    im = axs[0].imshow(M, cmap="viridis_r", aspect="auto")
    for i in range(len(a_vals)):
        for j in range(len(l_vals)):
            if not np.isnan(M[i, j]):
                axs[0].text(j, i, f"{M[i, j] / 1000:.1f}k", ha="center", va="center", fontsize=9, color="w")
    axs[0].set_xticks(range(len(l_vals)), [f"{l:g}" for l in l_vals]); axs[0].set_xlabel("Grokfast λ")
    axs[0].set_yticks(range(len(a_vals)), [f"{a:g}" for a in a_vals]); axs[0].set_ylabel("Grokfast α")
    axs[0].set_title("steps to 95% val acc (mean of 2 seeds, wd=1)")
    fig.colorbar(im, ax=axs[0])
    nc_rs = load_members("runs/E4", "normcon") + (load_members("runs/E4c") if Path("runs/E4c").exists() else [])
    by = defaultdict(list)
    for r in nc_rs:
        by[r["member"]["norm_ratio"]].append(r)
    xs = sorted(by)
    for r_ in xs:
        for r in by[r_]:
            t = r["t_grok_val"]
            axs[1].scatter(r_, t if t else r["group"]["steps"], marker="o" if t else "x",
                           color="#6a3d9a" if t else "#999999", s=18)
    axs[1].set_yscale("log"); axs[1].set_xlabel("weight-norm constraint (× init norm), wd = 0")
    axs[1].set_ylabel("steps to 95% val acc"); axs[1].set_title("norm constraint (x = not reached)")
    save(fig, "e4_tuning")


def fig_e3():
    rs = _e3_runs()
    methods = _ordered(list(dict.fromkeys(_key(r["name"]) for r in rs)), METHOD_ORDER)
    cap = rs[0]["group"]["steps"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.0), gridspec_kw={"wspace": 0.25, "width_ratios": [1.5, 1, 1, 1.5]})
    cols = plt.cm.tab10(np.arange(len(methods)))
    print(f"{'method':16s} {'t_mem':>14s} {'t_grok(test95)':>22s} {'final test':>10s} {'final norm':>10s} {'#key f':>6s}")
    for m, col in zip(methods, cols):
        mr = [r for r in rs if _key(r["name"]) == m]
        tg = [censored(r["t_grok"], cap + 1) for r in mr]
        axs[0].scatter([methods.index(m)] * len(tg), tg, color=col, s=16)
        axs[0].hlines(np.median(tg), methods.index(m) - 0.3, methods.index(m) + 0.3, color=col)
        for r in mr:
            h = r["hist"]
            axs[1].plot(np.maximum(h["step"], 1), h["test_acc"], color=col, lw=0.7, alpha=0.7)
            axs[2].plot(np.maximum(h["step"], 1), h["wnorm"], color=col, lw=0.7, alpha=0.7)
        nk = [int(n_key_freqs(_t(r["hist"]["f_energy"][-1:]))[0]) for r in mr]
        axs[3].scatter([methods.index(m)] * len(nk), nk, color=col, s=16)
        tm = [r["t_mem"] for r in mr]
        print(f"{m:16s} {str(tm):>14s} {str([r['t_grok'] for r in mr]):>22s} "
              f"{np.mean([r['final']['test_acc'] for r in mr]):10.4f} {np.mean([r['final']['wnorm'] for r in mr]):10.1f} {str(nk):>6s}")
    for ax in (axs[0], axs[3]):
        ax.set_xticks(range(len(methods)), [lab(m, True) for m in methods], fontsize=9, rotation=35, ha="right",
                      rotation_mode="anchor")
    axs[0].set_yscale("log"); axs[0].axhline(cap, color="#999", ls=":", lw=0.8)
    axs[0].set_title("steps to 95% test acc (dotted = budget)")
    axs[1].set_xscale("log"); axs[1].set_title("test accuracy"); axs[1].set_xlabel("step")
    axs[2].set_xscale("log"); axs[2].set_title("total weight norm"); axs[2].set_xlabel("step")
    axs[3].set_title("# key freqs (90% emb. energy) at end")
    from matplotlib.lines import Line2D
    axs[2].legend([Line2D([], [], color=c) for c in cols], [lab(m, True) for m in methods], frameon=False,
                  fontsize=9, loc="upper left")
    save(fig, "e3_methods")


def fig_e1():
    rs = load_members("runs/E1")
    fracs = sorted({r["group"]["frac"] for r in rs})
    wds = sorted({r["member"]["wd"] for r in rs})
    cap = rs[0]["group"]["steps"]
    T = np.full((len(wds), len(fracs)), np.nan)
    D = np.full_like(T, np.nan)
    G = np.zeros_like(T)
    for i, wd in enumerate(wds):
        for j, f in enumerate(fracs):
            sel = [r for r in rs if r["member"]["wd"] == wd and r["group"]["frac"] == f]
            tg = [censored(r["t_grok"], cap + 1) for r in sel]
            T[i, j] = np.median(tg)
            G[i, j] = np.mean([r["t_grok"] is not None for r in sel])
            ds = [r["t_grok"] - r["t_mem"] for r in sel if r["t_grok"] and r["t_mem"]]
            D[i, j] = np.median(ds) if ds else np.nan
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.1), gridspec_kw={"wspace": 0.45})
    im = axs[0].imshow(np.log10(T), cmap="viridis_r", aspect="auto", origin="lower")
    for i in range(len(wds)):
        for j in range(len(fracs)):
            med = (f">{cap // 1000}k" if T[i, j] > cap else f"{T[i, j]:.0f}" if T[i, j] < 1000
                   else f"{T[i, j] / 1000:.1f}k")
            txt = med + ("" if G[i, j] in (0, 1) else f"\n({G[i, j]:.0%})")
            axs[0].text(j, i, txt, ha="center", va="center", fontsize=8.5, color="w")
    axs[0].set_xticks(range(len(fracs)), [f"{f:g}" for f in fracs]); axs[0].set_xlabel("training fraction")
    axs[0].set_yticks(range(len(wds)), [f"{w:g}" for w in wds]); axs[0].set_ylabel("weight decay")
    axs[0].set_title("median $t_{grok}$ (% seeds grokked)")
    fig.colorbar(im, ax=axs[0], label="log10 steps", fraction=0.05, pad=0.03)
    print("log-log slope of delay vs wd (grokked runs, wd > 0):")
    for j, f in enumerate(fracs):
        c = plt.cm.viridis(j / max(1, len(fracs) - 1))
        xs = [(r["member"]["wd"], r["t_grok"] - r["t_mem"]) for r in rs
              if r["group"]["frac"] == f and r["t_grok"] and r["t_mem"] and r["member"]["wd"] > 0]
        if not xs:
            continue
        x, y = np.array(xs, dtype=float).T
        y = np.maximum(y, 25)  # delay can be 0 when grokking happens at the same eval as memorising
        axs[1].scatter(x * (1 + 0.04 * (j - 2)), y, color=c, s=10)
        if len(set(x)) >= 2:
            k, b = np.polyfit(np.log10(x), np.log10(y), 1)
            xx = np.array([x.min(), x.max()])
            axs[1].plot(xx, 10 ** (b + k * np.log10(xx)), color=c, lw=1, label=f"f={f:g}: slope {k:.2f}")
            print(f"  f={f:g}: slope {k:.2f} ({len(x)} runs)")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("weight decay")
    axs[1].set_ylabel("$t_{grok} - t_{mem}$ (steps)"); axs[1].legend(frameon=False, fontsize=8.5)
    axs[1].set_title("delay vs wd (slope −1: ∝ 1/wd)")
    for j, f in enumerate(fracs):
        c = plt.cm.viridis(j / max(1, len(fracs) - 1))
        sel = [r for r in rs if r["group"]["frac"] == f and r["member"]["wd"] == 1.0]
        for r in sel:
            axs[2].plot(np.maximum(r["hist"]["step"], 1), r["hist"]["test_acc"], color=c, lw=0.7)
    axs[2].set_xscale("log"); axs[2].set_xlabel("step"); axs[2].set_title("test acc at wd=1 (colour: fraction)")
    save(fig, "e1_phase")


def fig_e2():
    rs = load_members("runs/E2")
    cap = rs[0]["group"]["steps"]
    groups = _ordered(list(dict.fromkeys(r["group_name"] for r in rs)), SIZE_ORDER)
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 2.8))
    for gi, gname in enumerate(groups):
        sel = [r for r in rs if r["group_name"] == gname]
        tg = [censored(r["t_grok"], cap + 1) for r in sel]
        tm = [censored(r["t_mem"], cap + 1) for r in sel]
        axs[0].scatter([gi] * len(tg), tg, color=C["test"], s=16, label="t_grok (95% test)" if gi == 0 else None)
        axs[0].scatter([gi] * len(tm), tm, color=C["train"], s=16, marker="s", label="t_mem (99% train)" if gi == 0 else None)
        c = plt.cm.viridis(gi / max(1, len(groups) - 1))
        for r in sel:
            axs[1].plot(np.maximum(r["hist"]["step"], 1), r["hist"]["test_acc"], color=c, lw=0.7,
                        label=lab(gname, True) if r is sel[0] else None)
        print(gname, "t_mem", [r["t_mem"] for r in sel], "t_grok", [r["t_grok"] for r in sel],
              "final test", [round(r["final"]["test_acc"], 3) for r in sel])
    axs[0].set_xticks(range(len(groups)), [lab(g) for g in groups], fontsize=9); axs[0].set_yscale("log")
    axs[0].set_ylabel("steps"); axs[0].set_title("memorisation and grokking time")
    axs[0].axhline(cap, color="#999", ls=":", lw=0.8); axs[0].set_ylim(60, 4e5)
    axs[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    axs[1].set_xscale("log"); axs[1].set_xlabel("step"); axs[1].set_title("test accuracy"); axs[1].legend(frameon=False, fontsize=8.5)
    save(fig, "e2_size")



def fig_mech():
    """(a) logit Fourier concentration and final norm per E3 method; (b) frequency overlap by what is shared."""
    import json
    mech = json.loads(Path("runs/E3/mechanism.json").read_text())
    if Path("runs/E3b/mechanism.json").exists():
        mech += json.loads(Path("runs/E3b/mechanism.json").read_text())
    methods = _ordered(list(dict.fromkeys(_key(o["name"]) for o in mech)), METHOD_ORDER)
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.9), gridspec_kw={"wspace": 0.35, "width_ratios": [1.3, 1, 1]})
    cols = plt.cm.tab10(np.arange(len(methods)))
    for mi, (m, col) in enumerate(zip(methods, cols)):
        v = [o for o in mech if _key(o["name"]) == m]
        axs[0].scatter([mi] * len(v), [o["logit_top5_share"] for o in v], color=col, s=16)
        axs[1].scatter([o["wnorm"] for o in v], [o["emb_key_freqs"] for o in v], color=col, s=18, label=lab(m, True))
    axs[0].set_xticks(range(len(methods)), [lab(m, True) for m in methods], fontsize=9, rotation=35, ha="right",
                      rotation_mode="anchor")
    axs[0].set_title("logit energy on top-5 frequencies"); axs[0].set_ylim(0, 1.02)
    axs[1].set_xlabel("final weight norm"); axs[1].set_ylabel("# freqs for 90% emb. energy")
    axs[1].set_title("emb. sparsity vs norm"); axs[1].legend(frameon=False, fontsize=8.5)
    # overlap bars
    ov = json.loads(Path("runs/E6/init_vs_data.json").read_text())
    e3 = {o["name"]: set(o["logit_top_freqs"]) for o in mech}
    same_both = [len(e3[f"{m}_s{s}"] & e3[f"adamw_wd1_s{s}"]) / len(e3[f"{m}_s{s}"] | e3[f"adamw_wd1_s{s}"])
                 for m in ("grokfast_wd1", "grokfast_wd0") for s in range(5)]
    hw = json.loads(Path("runs/E6/hardware_rerun.json").read_text()) if Path("runs/E6/hardware_rerun.json").exists() else []
    bars = [("both\nCPU vs\nMPS", hw), ("both\nGF vs\nAdamW", same_both),
            ("init\nonly", ov["same init, diff data"]), ("data\nonly", ov["diff init, same data"]),
            ("neither", ov["diff init, diff data"])]
    bars = [(n, v) for n, v in bars if v]
    for bi, (n, v) in enumerate(bars):
        v = np.asarray(v)
        axs[2].bar(bi, v.mean(), color="#6a3d9a", alpha=0.75, width=0.65)
        axs[2].errorbar(bi, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=2, lw=0.8)
    axs[2].axhline(0.052, color="#999", ls=":", lw=0.8)
    axs[2].text(len(bars) - 0.5, 0.06, "chance", fontsize=8.5, color="#777", ha="right")
    axs[2].set_xticks(range(len(bars)), [n for n, _ in bars], fontsize=8.5)
    axs[2].set_title("top-5 freq. overlap"); axs[2].set_ylabel("Jaccard")
    save(fig, "mechanism")


if __name__ == "__main__":
    which = sys.argv[1:] or ["E0"]
    for w in which:
        globals()[f"fig_{w.lower()}"]()
