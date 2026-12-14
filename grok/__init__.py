"""Small, self-contained codebase for studying grokking on modular arithmetic.

Many independent models (an "ensemble") are trained in lock-step on one device:
every parameter is stored with a leading member dimension E, so a whole row of a
hyper-parameter grid runs in one process. Members are fully independent: own
init seed, own data split, own learning rate / weight decay / Grokfast / norm
constraint settings.
"""
