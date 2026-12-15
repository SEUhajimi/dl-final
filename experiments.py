"""Registry of all experiments. Each experiment is a list of groups; a group is one process
(an ensemble of members that share task, data fraction and model shape).

    python run.py E0 E1        # run experiments (completed groups are skipped)
    python run.py E1 --dry     # list groups and members
"""
import itertools
import json
from pathlib import Path

from grok.model import ModelCfg
from grok.train import GroupCfg, MemberCfg

SEEDS3 = [0, 1, 2]
SEEDS5 = [0, 1, 2, 3, 4]


def fmt(x):
    return f"{x:g}"


def e0():
    """Baseline reproduction (Nanda et al. 2023): a+b mod 113, 30% train, AdamW wd=1, no early stop."""
    g = GroupCfg(task="add", frac=0.3, steps=40_000, ckpt_every=1000)
    return [("base", g, [MemberCfg(f"s{s}", seed=s) for s in SEEDS5])]


def e1():
    """Controlled #1: weight decay x training fraction."""
    groups = []
    for frac in [0.2, 0.3, 0.4, 0.5, 0.7]:
        g = GroupCfg(task="add", frac=frac, steps=40_000, patience=1000)
        ms = [MemberCfg(f"wd{fmt(wd)}_s{s}", seed=s, wd=wd)
              for wd, s in itertools.product([0.0, 0.1, 0.3, 1.0, 3.0], SEEDS3)]
        groups.append((f"f{fmt(frac)}", g, ms))
    return groups


def e2():
    """Controlled #2: model width (1 layer) and depth (2 layers at d=128)."""
    groups = []
    for d, L in [(32, 1), (64, 1), (128, 1), (256, 1), (128, 2)]:
        g = GroupCfg(task="add", frac=0.3, steps=40_000, patience=1000,
                     model=ModelCfg(d_model=d, d_mlp=4 * d, n_heads=4, n_layers=L))
        groups.append((f"d{d}_L{L}", g, [MemberCfg(f"s{s}", seed=s) for s in SEEDS3]))
    return groups


def e4():
    """Tuning of the accelerators on VAL: Grokfast (alpha, lambda) at wd=1; norm-constraint ratio at wd=0."""
    g = GroupCfg(task="add", frac=0.3, steps=20_000, patience=1000)
    gf = [MemberCfg(f"gf_a{fmt(a)}_l{fmt(l)}_s{s}", seed=s, wd=1.0, gf_alpha=a, gf_lamb=l)
          for a, l, s in itertools.product([0.9, 0.95, 0.98, 0.99], [0.5, 1.0, 2.0, 5.0], [0, 1])]
    nc = [MemberCfg(f"nc_r{fmt(r)}_s{s}", seed=s, wd=0.0, norm_ratio=r)
          for r, s in itertools.product([0.2, 0.3, 0.4, 0.5, 0.6, 0.8], [0, 1])]
    return [("grokfast", g, gf), ("normcon", g, nc)]


def e4b():
    """Grid extension: the best E4 Grokfast setting was at the lambda boundary (5) -> try larger lambda.

    Budget 8k steps: in a first attempt every member passed 95% val acc within 4k steps but none stayed
    >= 99% for 1000 steps (unstable), so the early stop never fired; t_grok_val is unaffected by the cut.
    """
    g = GroupCfg(task="add", frac=0.3, steps=8_000, patience=1000)
    gf = [MemberCfg(f"gf_a{fmt(a)}_l{fmt(l)}_s{s}", seed=s, wd=1.0, gf_alpha=a, gf_lamb=l)
          for a, l, s in itertools.product([0.8, 0.9, 0.95], [10.0, 20.0], [0, 1])]
    return [("grokfast_hi", g, gf)]


def e4c():
    """Grid extension for the norm constraint: E4 showed only ratio 0.8 learns -> finer sweep around it."""
    g = GroupCfg(task="add", frac=0.3, steps=20_000, patience=1000)
    nc = [MemberCfg(f"nc_r{fmt(r)}_s{s}", seed=s, wd=0.0, norm_ratio=r)
          for r, s in itertools.product([0.7, 0.75, 0.85, 0.9, 1.0, 1.2], [0, 1])]
    return [("normcon_fine", g, nc)]


def e6():
    """What fixes the key frequencies? Init seed x data-split seed, baseline training (AdamW wd=1)."""
    g = GroupCfg(task="add", frac=0.3, steps=40_000, patience=1000)
    ms = [MemberCfg(f"i{i}_d{d}_s{i}", seed=i, data_seed=d) for i, d in itertools.product(range(4), range(4))]
    return [("init_x_data", g, ms)]


def _choice():
    """Hyper-parameters picked on validation from E4 (written by select_e4.py)."""
    f = Path(__file__).parent / "configs" / "e3_choice.json"
    if not f.exists():
        raise SystemExit("configs/e3_choice.json missing: run E4 and select_e4.py first")
    return json.loads(f.read_text())


def _methods(c):
    """The compared training methods, with the E4-selected hyper-parameters."""
    a, l, r = c["gf_alpha"], c["gf_lamb"], c["norm_ratio"]
    return {
        "adamw_wd1": dict(wd=1.0),
        "adamw_wd0": dict(wd=0.0),
        "grokfast_wd1": dict(wd=1.0, gf_alpha=a, gf_lamb=l),
        "grokfast_wd0": dict(wd=0.0, gf_alpha=a, gf_lamb=l),
        "normcon_wd0": dict(wd=0.0, norm_ratio=r),
    }


def e3():
    """Extension: compare accelerators (5 seeds each) on the baseline task."""
    g = GroupCfg(task="add", frac=0.3, steps=40_000, patience=2000)
    ms = [MemberCfg(f"{k}_s{s}", seed=s, **kw) for k, kw in _methods(_choice()).items() for s in SEEDS5]
    return [("methods", g, ms)]


def e3b():
    """Norm constraint revisited with 5 seeds after the finer sweep E4c.

    E4 picked r=0.8, which E4c shows lies at the edge of the region where the training set can be fitted
    (one of two seeds underfits for r <= 0.8). On validation, E4 + E4c select r=0.85 (mean 500 steps to 95% val).
    r=1.0 and 1.2 test the prediction that a larger constrained norm brings the delay back.
    """
    g = GroupCfg(task="add", frac=0.3, steps=40_000, patience=2000)
    ms = [MemberCfg(f"normcon_r{fmt(r)}_wd0_s{s}", seed=s, wd=0.0, norm_ratio=r)
          for r in [0.85, 1.0, 1.2] for s in SEEDS5]
    return [("normcon5", g, ms)]


def e5():
    """Transfer: the same methods on harder / different operations."""
    groups = []
    for task in ["x2xyy2", "sub"]:
        g = GroupCfg(task=task, frac=0.3, steps=40_000, patience=2000)
        ms = [MemberCfg(f"{k}_s{s}", seed=s, **kw) for k, kw in _methods(_choice()).items() for s in SEEDS3]
        groups.append((task, g, ms))
    return groups


EXPERIMENTS = {"E0": e0, "E1": e1, "E2": e2, "E3": e3, "E3b": e3b, "E4": e4, "E4b": e4b, "E4c": e4c, "E6": e6, "E5": e5}
