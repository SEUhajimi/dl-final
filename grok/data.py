"""Modular-arithmetic datasets and per-member train / val / test splits."""
import torch

TASKS = ("add", "sub", "x2xyy2", "div")


def all_pairs(task: str, p: int):
    """All valid (a, b) pairs as token sequences `a b =` and their labels.

    Returns tokens [N, 3] (long; '=' is token p) and labels [N] (long, in [0, p)).
    """
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    if task == "add":
        y = (a + b) % p
    elif task == "sub":
        y = (a - b) % p
    elif task == "x2xyy2":
        y = (a * a + a * b + b * b) % p
    elif task == "div":  # a / b = a * b^(p-2) mod p, b != 0
        keep = b != 0
        a, b = a[keep], b[keep]
        inv = torch.tensor([pow(int(x), p - 2, p) for x in b])
        y = (a * inv) % p
    else:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")
    tokens = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    return tokens, y


def split_masks(n: int, frac: float, seed: int):
    """Random split of n examples: a `frac` share for training, the rest 50/50 val / test.

    Returns three bool masks of shape [n]. The split depends only on (n, frac, seed).
    """
    g = torch.Generator().manual_seed(10_000 + seed)
    perm = torch.randperm(n, generator=g)
    n_train = round(frac * n)
    n_val = (n - n_train) // 2
    masks = []
    for idx in (perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]):
        m = torch.zeros(n, dtype=torch.bool)
        m[idx] = True
        masks.append(m)
    return masks
