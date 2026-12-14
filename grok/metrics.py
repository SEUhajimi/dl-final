"""Evaluation and progress measures."""
import math

import torch
import torch.nn.functional as F

from .model import ModelCfg, forward


@torch.no_grad()
def evaluate(P, cfg: ModelCfg, tokens, labels, masks: dict, chunk=4096):
    """Loss / accuracy of every member on each split.

    tokens [N, 3], labels [N] (shared by all members); masks: split name -> bool [E, N].
    Returns dict like {'train_loss': [E], 'train_acc': [E], ...}.
    """
    E = next(iter(P.values())).shape[0]
    losses, correct = [], []
    for i in range(0, tokens.shape[0], chunk):
        t = tokens[i:i + chunk]
        y = labels[i:i + chunk]
        logits = forward(P, t.unsqueeze(0).expand(E, -1, -1), cfg)
        losses.append(F.cross_entropy(logits.transpose(1, 2), y.unsqueeze(0).expand(E, -1), reduction="none"))
        correct.append((logits.argmax(-1) == y).float())
    losses, correct = torch.cat(losses, 1), torch.cat(correct, 1)
    out = {}
    for name, m in masks.items():
        m = m.float()
        cnt = m.sum(1)
        out[f"{name}_loss"] = (losses * m).sum(1) / cnt
        out[f"{name}_acc"] = (correct * m).sum(1) / cnt
    return out


def fourier_basis(p: int, device=None) -> torch.Tensor:
    """Orthonormal Fourier basis over Z_p: rows [const, cos1, sin1, cos2, sin2, ...], shape [p, p]."""
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.ones(p, dtype=torch.float64)]
    for k in range(1, (p - 1) // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p))
        rows.append(torch.sin(2 * math.pi * k * x / p))
    B = torch.stack(rows)
    B = B / B.norm(dim=1, keepdim=True)
    return B.float().to(device)


@torch.no_grad()
def embedding_freq_energy(P, p: int, basis=None) -> torch.Tensor:
    """Share of the number-token embedding's squared norm in each frequency, [E, 1 + (p-1)/2].

    Column 0 is the constant component, column k the (cos k, sin k) pair. A generalising
    modular-addition network concentrates this on a few "key frequencies" (Nanda et al. 2023).
    """
    W = P["emb"][:, :p]  # E p d
    if basis is None:
        basis = fourier_basis(p, W.device)
    C = torch.einsum("fp,epd->efd", basis, W).pow(2).sum(-1)  # E p
    energy = torch.cat([C[:, :1], C[:, 1::2] + C[:, 2::2]], dim=1)
    return energy / energy.sum(1, keepdim=True)


def n_key_freqs(energy: torch.Tensor, share=0.9) -> torch.Tensor:
    """Smallest number of frequencies that hold `share` of the embedding energy, per member."""
    e = energy.sort(dim=-1, descending=True).values.cumsum(-1)
    return (e < share).sum(-1) + 1
