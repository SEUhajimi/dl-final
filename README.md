# Grokking: what sets the delay, and do accelerators work the same way?

NYU Deep Learning, Fall 2026 — Project 3. Report: `report/report.pdf` (source `report/report.tex`, AAAI-21 style, included; build with `tectonic report.tex` in `report/`).

**Question.** Small transformers trained on modular addition first memorise the training set and only much
later generalise ("grokking"). We measure how the length of this delay depends on weight decay, the amount of
training data and model size, and test whether two published accelerators — Grokfast (gradient filtering) and
an Omnigrok-style weight-norm constraint — shorten it by reaching the same Fourier circuit faster.

## Setup
macOS / Linux:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # torch >= 2.3, numpy, matplotlib
python tests/test_ensemble.py           # correctness checks (CPU, < 1 min)
```
Windows (PowerShell), with an NVIDIA GPU:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1             # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build; omit the URL for CPU only
pip install numpy matplotlib
python -c "import torch; print(torch.cuda.is_available())"             # should print True
python tests/test_ensemble.py
```
Runs on CUDA, Apple MPS or CPU (`--device`); the device is picked automatically (cuda > mps > cpu) and stored in
every member's summary json (runs before Dec 15 do not record it: E0, E3, E4 ran on Apple MPS, E2 1-layer on CPU).

## Status
All experiments are finished and their results are committed under `runs/` (summaries `.json`, learning curves
`.npz`; final weights `.pt` only for E0, E3; the others are git-ignored). `python tools/status.py` prints a table.
E0, E1, E3, E3b, E4, E5, E6 and E2 (2-layer) ran on Apple MPS; E2 (1-layer widths), E4b, E4c on CPU.

## Reproducing the experiments
| command | what | time on Apple M3 |
|---|---|---|
| `python run.py E0` | baseline reproduction, 5 seeds, checkpoints every 1k steps | 40 min (MPS) |
| `python run.py E4 && python select_e4.py` | tune Grokfast / norm constraint on validation → `configs/e3_choice.json` | 1.9 h (MPS) |
| `python run.py E4b E4c` | grid extensions (larger Grokfast λ; finer norm ratios) | 5.2 h (CPU) |
| `python run.py E1` | weight decay × training fraction (75 runs) | 7.0 h (MPS) |
| `python run.py E2` | model width / depth | 3.1 h (mostly CPU) |
| `python run.py E3` | method comparison, 5 seeds | 2.3 h (MPS) |
| `python run.py E3b` | norm constraint r ∈ {0.85, 1.0, 1.2}, 5 seeds | 1.0 h (MPS) |
| `python run.py E5` | subtraction and a²+ab+b² | 4.1 h (MPS) |
| `python run.py E6` | init seed × data-split seed: what fixes the key frequencies | 31 min (MPS) |
| `python analysis_mechanism.py` | logit Fourier concentration, restricted/excluded loss, frequency overlap (needs `.pt`) | ~1 min |
| `python make_figures.py E0 E0_progress E1 E2 E3 E4 mech` | all figures → `figures/` | ~1 min |

Every group of runs writes `runs/<EXP>/<group>/members/<name>.{json,npz}` (summary + full learning curves);
finished groups are skipped when a command is re-run. Model weights (`*.pt`) are not committed.

## Code
- `grok/data.py` — modular-arithmetic datasets; per-seed train / val / test split (val = 50% of held-out pairs, used
  only for hyper-parameter selection; all reported numbers are on test).
- `grok/model.py` — 1- or 2-layer transformer (Nanda et al. 2023), vectorised over an ensemble of independent models.
- `grok/optim.py` — AdamW (matches `torch.optim.AdamW`), Grokfast-EMA, weight-norm constraint, all per member.
- `grok/train.py` — training loop with evaluation, early stopping on validation, member compaction.
- `grok/metrics.py`, `grok/progress.py` — accuracy/loss, Fourier embedding spectrum, restricted / excluded loss.
- `experiments.py` — every experiment's configuration; `run.py` — runner; `make_figures.py` — figures.

## Acknowledgements
Code written for this project with the help of Claude (Anthropic) as a coding assistant; all code was
reviewed and tested by the authors. Architecture and hyper-parameters follow Nanda et al. (2023); Grokfast follows
Lee et al. (2024); the norm constraint follows Liu et al. (2023, Omnigrok). No external code was copied.
