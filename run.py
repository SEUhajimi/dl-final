"""Run experiments from experiments.py; results go to runs/<EXP>/<group>/.

    python run.py E0 E4 E1 [--device mps|cuda|cpu] [--dry] [--only GROUP]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

from experiments import EXPERIMENTS
from grok.train import train_group


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--only", default=None, help="run only this group")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    device = pick_device(args.device)
    for exp in args.experiments:
        for name, g, members in EXPERIMENTS[exp]():
            if args.only and name != args.only:
                continue
            out = Path(args.out) / exp / name
            tag = f"[{exp}/{name}] {len(members)} members, task={g.task} frac={g.frac} d={g.model.d_model} L={g.model.n_layers}"
            if args.dry:
                print(tag, [m.name for m in members])
                continue
            if (out / "done.json").exists():
                print(tag, "already done, skipping")
                continue
            out.mkdir(parents=True, exist_ok=True)
            logf = open(out / "log.txt", "a")

            def log(msg, _f=logf, _t=f"[{exp}/{name}]"):
                line = f"{time.strftime('%H:%M:%S')} {_t} {msg}"
                print(line, flush=True)
                _f.write(line + "\n")
                _f.flush()

            log(f"start on {device}: {tag}")
            train_group(g, members, out, device=device, log=log)
            log("done")
            logf.close()


if __name__ == "__main__":
    main()
