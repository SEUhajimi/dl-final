"""Correctness checks for the vectorised ensemble code.

Run: python -m pytest -q tests   (or python tests/test_ensemble.py)
"""
import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grok.data import all_pairs, split_masks  # noqa: E402
from grok.model import ModelCfg, forward, init_ensemble, init_params  # noqa: E402
from grok.optim import EnsembleAdamW  # noqa: E402
from grok.train import GroupCfg, MemberCfg, train_group  # noqa: E402


def reference_forward(P, tokens, cfg):
    """Plain single-model transformer written independently of grok.model (full causal attention)."""
    d, H = cfg.d_model, cfg.n_heads
    c = d // H
    h = P["emb"][tokens] + P["pos"]  # n T d
    n, T, _ = h.shape
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    for l in range(cfg.n_layers):
        q = (h @ P[f"q{l}"]).view(n, T, H, c).transpose(1, 2)
        k = (h @ P[f"k{l}"]).view(n, T, H, c).transpose(1, 2)
        v = (h @ P[f"v{l}"]).view(n, T, H, c).transpose(1, 2)
        a = (q @ k.transpose(-1, -2) / math.sqrt(c)).masked_fill(mask, float("-inf")).softmax(-1)
        z = (a @ v).transpose(1, 2).reshape(n, T, d)
        h = h + z @ P[f"o{l}"]
        h = h + torch.relu(h @ P[f"win{l}"] + P[f"bin{l}"]) @ P[f"wout{l}"] + P[f"bout{l}"]
    return h[:, -1] @ P["unemb"]


def test_forward_matches_reference():
    for n_layers in (1, 2):
        cfg = ModelCfg(p=23, d_model=32, n_heads=4, d_mlp=64, n_layers=n_layers)
        seeds = [3, 7, 11]
        P = init_ensemble(cfg, seeds, "cpu")
        tok, _ = all_pairs("add", cfg.p)
        tok = tok[:100]
        out = forward(P, tok.unsqueeze(0).expand(3, -1, -1), cfg)
        for e, s in enumerate(seeds):
            ref = reference_forward(init_params(cfg, s), tok, cfg)
            assert torch.allclose(out[e], ref, atol=1e-5), (n_layers, e, (out[e] - ref).abs().max())


def test_adamw_matches_torch():
    cfg = ModelCfg(p=23, d_model=32, n_heads=4, d_mlp=64)
    tok, y = all_pairs("add", cfg.p)
    lrs, wds = [1e-3, 3e-3], [1.0, 0.1]
    P = init_ensemble(cfg, [0, 1], "cpu")
    opt = EnsembleAdamW(P, torch.tensor(lrs), torch.tensor(wds), warmup=0)
    for _ in range(5):
        logits = forward(P, tok.unsqueeze(0).expand(2, -1, -1), cfg)
        loss = sum(F.cross_entropy(logits[e], y) for e in range(2))
        for p in P.values():
            p.grad = None
        loss.backward()
        opt.step()
    for e, s in enumerate([0, 1]):
        Q = {k: v.clone().requires_grad_() for k, v in init_params(cfg, s).items()}
        topt = torch.optim.AdamW(Q.values(), lr=lrs[e], weight_decay=wds[e], betas=(0.9, 0.98))
        for _ in range(5):
            topt.zero_grad()
            F.cross_entropy(reference_forward(Q, tok, cfg), y).backward()
            topt.step()
        for k in Q:
            assert torch.allclose(P[k][e], Q[k], atol=1e-5), (e, k, (P[k][e] - Q[k]).abs().max())


def test_members_are_independent():
    """A member trained inside an ensemble (with early-finishing neighbours) == trained alone."""
    cfg = ModelCfg(p=23, d_model=32, n_heads=4, d_mlp=64)
    g = GroupCfg(task="add", frac=0.5, model=cfg, steps=60, eval_every=10, fourier_every=10)
    ms = [MemberCfg("a", seed=0, wd=1.0), MemberCfg("b", seed=1, wd=0.1, gf_lamb=2.0),
          MemberCfg("c", seed=2, wd=0.0, norm_ratio=0.8)]
    with tempfile.TemporaryDirectory() as d:
        train_group(g, ms, Path(d) / "ens", log=lambda *_: None)
        for m in ms:
            train_group(g, [m], Path(d) / m.name, log=lambda *_: None)
            a = torch.load(Path(d) / "ens" / "members" / f"{m.name}.pt")
            b = torch.load(Path(d) / m.name / "members" / f"{m.name}.pt")
            for k in a:
                assert torch.allclose(a[k], b[k], atol=1e-5), (m.name, k)


def test_splits():
    tok, y = all_pairs("add", 23)
    tr, va, te = split_masks(len(y), 0.3, seed=0)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert (tr | va | te).all() and tr.sum() == round(0.3 * len(y))
    tok, y = all_pairs("div", 23)
    assert len(y) == 23 * 22 and ((tok[:, 1] * y) % 23 == tok[:, 0]).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
