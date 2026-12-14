"""An ensemble of small decoder-only transformers (Nanda et al. 2023 architecture).

Parameters live in a plain dict of tensors with a leading member dimension E.
Architecture: token + learned position embeddings, `n_layers` blocks of causal
multi-head attention and a ReLU MLP (with residual connections, no LayerNorm),
unembedding to p classes. The prediction is read at the last position ('=').
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ModelCfg:
    p: int = 113
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 1
    n_ctx: int = 3

    @property
    def vocab(self):
        return self.p + 1  # numbers 0..p-1 and '='


def init_params(cfg: ModelCfg, seed: int) -> dict:
    """Parameters of ONE model (no member dimension), initialised as in Nanda et al. 2023.

    Each model's init depends only on its own seed, so a model is identical whether
    it is trained alone or inside any ensemble.
    """
    g = torch.Generator().manual_seed(seed)
    d, dm, V = cfg.d_model, cfg.d_mlp, cfg.vocab

    def rn(*shape, scale):
        return torch.randn(*shape, generator=g) / math.sqrt(scale)

    P = {"emb": rn(V, d, scale=d), "pos": rn(cfg.n_ctx, d, scale=d)}
    for l in range(cfg.n_layers):
        P[f"q{l}"] = rn(d, d, scale=d)
        P[f"k{l}"] = rn(d, d, scale=d)
        P[f"v{l}"] = rn(d, d, scale=d)
        P[f"o{l}"] = rn(d, d, scale=d)
        P[f"win{l}"] = rn(d, dm, scale=d)
        P[f"bin{l}"] = torch.zeros(dm)
        P[f"wout{l}"] = rn(dm, d, scale=d)
        P[f"bout{l}"] = torch.zeros(d)
    P["unemb"] = rn(d, cfg.p, scale=cfg.p)
    return P


def init_ensemble(cfg: ModelCfg, seeds, device) -> dict:
    singles = [init_params(cfg, s) for s in seeds]
    return {k: torch.stack([s[k] for s in singles]).to(device).requires_grad_()
            for k in singles[0]}


def _attend(q, k, v, causal_last_only):
    """q: [E,n,(3,)H,c]; k, v: [E,n,3,H,c]."""
    c = q.shape[-1]
    if causal_last_only:  # the last position attends to every position
        a = torch.einsum("enhc,enkhc->enhk", q, k) / math.sqrt(c)
        return torch.einsum("enhk,enkhc->enhc", a.softmax(-1), v)
    a = torch.einsum("enqhc,enkhc->enhqk", q, k) / math.sqrt(c)
    T = q.shape[2]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)
    a = a.masked_fill(mask, float("-inf")).softmax(-1)
    return torch.einsum("enhqk,enkhc->enqhc", a, v)


def forward(P: dict, tokens: torch.Tensor, cfg: ModelCfg) -> torch.Tensor:
    """tokens [E, n, 3] (long) -> logits [E, n, p] at the last position."""
    E, n, T = tokens.shape
    d, H = cfg.d_model, cfg.n_heads
    c = d // H
    offset = (torch.arange(E, device=tokens.device) * cfg.vocab).view(E, 1, 1)
    h = F.embedding(tokens + offset, P["emb"].reshape(E * cfg.vocab, d))  # E n T d
    h = h + P["pos"][:, None]
    for l in range(cfg.n_layers):
        hf = h.reshape(E, n * T, d)
        k = torch.bmm(hf, P[f"k{l}"]).view(E, n, T, H, c)
        v = torch.bmm(hf, P[f"v{l}"]).view(E, n, T, H, c)
        if l == cfg.n_layers - 1:
            # Only the last position feeds the output, so the last block is computed there only.
            x = h[:, :, -1]  # E n d
            q = torch.bmm(x, P[f"q{l}"]).view(E, n, H, c)
            z = _attend(q, k, v, causal_last_only=True).reshape(E, n, d)
            x = x + torch.bmm(z, P[f"o{l}"])
            m = torch.relu(torch.bmm(x, P[f"win{l}"]) + P[f"bin{l}"][:, None])
            h = x + torch.bmm(m, P[f"wout{l}"]) + P[f"bout{l}"][:, None]
        else:
            q = torch.bmm(hf, P[f"q{l}"]).view(E, n, T, H, c)
            z = _attend(q, k, v, causal_last_only=False).reshape(E, n * T, d)
            hf = hf + torch.bmm(z, P[f"o{l}"])
            m = torch.relu(torch.bmm(hf, P[f"win{l}"]) + P[f"bin{l}"][:, None])
            hf = hf + torch.bmm(m, P[f"wout{l}"]) + P[f"bout{l}"][:, None]
            h = hf.view(E, n, T, d)
    return torch.bmm(h, P["unemb"])  # E n p


def n_params(cfg: ModelCfg) -> int:
    return sum(t.numel() for t in init_params(cfg, 0).values())
