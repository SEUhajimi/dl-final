"""Train one group of ensemble members and write their histories to disk."""
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import all_pairs, split_masks
from .metrics import embedding_freq_energy, evaluate, fourier_basis
from .model import ModelCfg, forward, init_ensemble
from .optim import EnsembleAdamW, GrokfastEMA, NormConstraint, member_norm


@dataclass
class MemberCfg:
    name: str
    seed: int = 0  # model init (and data split unless data_seed is set)
    data_seed: int = None  # train/val/test split seed; None -> same as seed
    lr: float = 1e-3
    wd: float = 1.0
    gf_alpha: float = 0.98
    gf_lamb: float = 0.0  # Grokfast strength; 0 = off
    norm_ratio: float = 0.0  # weight-norm constraint (x init norm); 0 = off


@dataclass
class GroupCfg:
    task: str = "add"
    frac: float = 0.3
    model: ModelCfg = field(default_factory=ModelCfg)
    steps: int = 30_000
    eval_every: int = 50
    fourier_every: int = 250
    patience: int = 0  # stop a member once val acc >= 99% for this many steps; 0 = never stop early
    ckpt_every: int = 0  # save all members' weights every k steps; 0 = only final weights
    betas: tuple = (0.9, 0.98)
    warmup: int = 10


def _first(steps, values, thr):
    hit = np.nonzero(np.asarray(values) >= thr)[0]
    return int(steps[hit[0]]) if len(hit) else None


def train_group(g: GroupCfg, members: list, out_dir, device="cpu", log=print):
    out_dir = Path(out_dir)
    (out_dir / "members").mkdir(parents=True, exist_ok=True)
    cfg = g.model
    E = len(members)
    tokens, labels = all_pairs(g.task, cfg.p)
    N = tokens.shape[0]
    splits = [split_masks(N, g.frac, m.seed if m.data_seed is None else m.data_seed) for m in members]
    masks = {name: torch.stack([s[i] for s in splits]).to(device) for i, name in enumerate(("train", "val", "test"))}
    tr_idx = torch.stack([s[0].nonzero().squeeze(1) for s in splits])  # E n_train
    xtr, ytr = tokens[tr_idx].to(device), labels[tr_idx].to(device)
    tokens, labels = tokens.to(device), labels.to(device)

    vec = lambda attr: torch.tensor([float(getattr(m, attr)) for m in members], device=device)
    P = init_ensemble(cfg, [m.seed for m in members], device)
    opt = EnsembleAdamW(P, vec("lr"), vec("wd"), betas=g.betas, warmup=g.warmup)
    gf = GrokfastEMA(P, vec("gf_alpha"), vec("gf_lamb")) if any(m.gf_lamb for m in members) else None
    nc = NormConstraint(P, vec("norm_ratio")) if any(m.norm_ratio for m in members) else None
    basis = fourier_basis(cfg.p, device)

    active = list(members)
    hist = {m.name: {k: [] for k in ("step", "train_loss", "train_acc", "val_loss", "val_acc",
                                     "test_loss", "test_acc", "wnorm", "emb_norm")} for m in members}
    fhist = {m.name: {"step": [], "energy": []} for m in members}
    val_since = {m.name: None for m in members}
    t0 = time.time()

    def finish(i, reason, step):
        m = active[i]
        h = {k: np.asarray(v) for k, v in hist[m.name].items()}
        np.savez_compressed(out_dir / "members" / f"{m.name}.npz", **h,
                            f_step=np.asarray(fhist[m.name]["step"]),
                            f_energy=np.asarray(fhist[m.name]["energy"], dtype=np.float32))
        torch.save({k: t[i].detach().cpu().clone() for k, t in P.items()}, out_dir / "members" / f"{m.name}.pt")
        s = h["step"]
        summary = dict(
            member=asdict(m), group={**asdict(g), "model": asdict(cfg)}, stop_reason=reason, last_step=step,
            t_mem=_first(s, h["train_acc"], 0.99),
            t_grok_val=_first(s, h["val_acc"], 0.95),
            t_grok=_first(s, h["test_acc"], 0.95),
            t_grok99=_first(s, h["test_acc"], 0.99),
            final={k: float(h[k][-1]) for k in h if k != "step"},
            wall_seconds=time.time() - t0, device=str(device), torch_version=torch.__version__,
        )
        with open(out_dir / "members" / f"{m.name}.json", "w") as f:
            json.dump(summary, f, indent=1)

    def record(step):
        ev = evaluate(P, cfg, tokens, labels, masks)
        ev["wnorm"] = member_norm(P)
        ev["emb_norm"] = P["emb"].detach().flatten(1).norm(dim=1)
        ev = {k: v.cpu().numpy() for k, v in ev.items()}
        do_f = step % g.fourier_every == 0
        energy = embedding_freq_energy(P, cfg.p, basis).cpu().numpy() if do_f else None
        done = []
        for i, m in enumerate(active):
            h = hist[m.name]
            h["step"].append(step)
            for k in ev:
                h[k].append(float(ev[k][i]))
            if do_f:
                fhist[m.name]["step"].append(step)
                fhist[m.name]["energy"].append(energy[i])
            if not math.isfinite(h["train_loss"][-1]):
                done.append((i, "diverged"))
                continue
            if g.patience:
                if h["val_acc"][-1] >= 0.99:
                    val_since[m.name] = val_since[m.name] if val_since[m.name] is not None else step
                    if step - val_since[m.name] >= g.patience:
                        done.append((i, "converged"))
                else:
                    val_since[m.name] = None
        return done, ev

    def compact(done, step):
        nonlocal active, xtr, ytr, masks
        for i, reason in done:
            finish(i, reason, step)
        drop = {i for i, _ in done}
        keep = [i for i in range(len(active)) if i not in drop]
        if not keep:
            active = []
            return
        idx = torch.tensor(keep, device=device)
        for k in list(P):
            P[k] = P[k].detach()[idx].requires_grad_()
        opt.keep(idx)
        if gf:
            gf.keep(idx)
        if nc:
            nc.keep(idx)
        active = [active[i] for i in keep]
        xtr, ytr = xtr[idx], ytr[idx]
        masks = {k: v[idx] for k, v in masks.items()}

    def ckpt(step):
        d = out_dir / "ckpt"
        d.mkdir(exist_ok=True)
        torch.save({"names": [m.name for m in active], "step": step,
                    "params": {k: v.detach().cpu().clone() for k, v in P.items()}}, d / f"step_{step:06d}.pt")

    done, _ = record(0)
    if g.ckpt_every:
        ckpt(0)
    for step in range(1, g.steps + 1):
        n = xtr.shape[1]
        logits = forward(P, xtr, cfg)
        loss = F.cross_entropy(logits.reshape(-1, cfg.p), ytr.reshape(-1), reduction="sum") / n
        for p in P.values():
            p.grad = None
        loss.backward()
        if gf:
            gf.apply()
        opt.step()
        if nc:
            nc.apply()
        if g.ckpt_every and step % g.ckpt_every == 0:
            ckpt(step)
        if step % g.eval_every == 0 or step == g.steps:
            done, ev = record(step)
            if step == g.steps:
                done = [(i, "max_steps") for i in range(len(active))]
            if step % 1000 == 0 or done:
                log(f"step {step:6d}  active {len(active):3d}  {time.time() - t0:7.0f}s  "
                    f"train_acc [{ev['train_acc'].min():.3f},{ev['train_acc'].max():.3f}]  "
                    f"test_acc [{ev['test_acc'].min():.3f},{ev['test_acc'].max():.3f}]"
                    + (f"  finished {[active[i].name for i, _ in done]}" if done else ""))
            if done:
                compact(done, step)
            if not active:
                break
    with open(out_dir / "done.json", "w") as f:
        json.dump({"seconds": time.time() - t0, "members": [m.name for m in members]}, f)
