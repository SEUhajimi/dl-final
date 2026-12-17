# Grokking: what sets the delay, and do accelerators work the same way?

NYU Deep Learning, Fall 2026 — Project 3.

**Question.** Small transformers trained on modular addition first memorise the training set and only much
later generalise ("grokking"). We measure how the length of this delay depends on weight decay, the amount of
training data and model size, and test whether two published accelerators — Grokfast (gradient filtering) and
an Omnigrok-style weight-norm constraint — shorten it by reaching the same Fourier circuit faster.

**Start here:** [`results.ipynb`](results.ipynb) recomputes every number and shows every figure of the report from
the saved runs in `runs/`, without any training.

## Main results
Modular addition, p = 113, 1-layer transformer, 30% training data unless noted; 3–5 seeds per setting; all numbers
on the held-out test split.
- **Baseline reproduces** (`figures/e0_*`): memorisation at 150 steps, grokking at 4.2k–10k steps; weight norm
  42 → 60 → 35; 4–5 key Fourier frequencies; restricted / excluded loss move before the test loss.
- **Delay ∝ 1/weight decay** (`figures/e1_phase`): log–log slopes −1.03 to −1.28 for training fractions 0.3–0.7.
  More data and wider models shorten the delay; a second layer speeds up only memorisation (`figures/e2_size`).
- **Grokfast** (`figures/e3_methods`): ≈4–5× faster than AdamW (not the reported 50×), saturating at λ ≈ 5; with
  weight decay it ends in the same state as AdamW.
- **Norm constraint**: at r = 0.85 × init norm all 5 seeds generalise at 300–750 steps with no delay; r ≤ 0.8
  underfits on some seeds, r = 1.2 brings the delay back (median 7.45k). The right r is task-dependent.
- **Mechanism** (`figures/mechanism`): Grokfast without weight decay still builds the Fourier circuit (logits
  concentrated, restricted loss ≈ 0) but never removes the memorising components — weight decay does the cleanup.
  Which frequencies are used is fixed by the combination of initialisation and data split (Jaccard 0.70 if both are
  shared, 0.10 / 0.13 if only one, 0.04 if neither; chance 0.05).
- **Other operations**: on a − b the ranking of methods is the same; on a² + ab + b² nothing groks within 40k steps.

## Repository layout
```
grok/                 library: data, model, optimisers, training loop, metrics, progress measures
experiments.py        configuration of every experiment (E0–E6)
run.py                runs experiments → runs/<EXP>/<group>/
select_e4.py          selects Grokfast / norm-constraint settings on the validation split
analysis_mechanism.py Fourier / restricted-excluded-loss analysis of the final networks
make_figures.py       all figures → figures/
results.ipynb         executed notebook: all tables and figures from the saved runs
tests/                correctness tests
tools/status.py       table of all runs and their status
configs/              hyper-parameters selected on validation (used by E3, E5)
runs/                 saved results of all 249 runs
figures/              figures (PDF and PNG)
report/               AAAI-21 template and bibliography
```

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
python tests/test_ensemble.py
```
To open the notebook locally: `pip install notebook && jupyter notebook results.ipynb` (GitHub also renders it).

## Data, model, hyper-parameters and compute
- **Data.** All p² = 12,769 pairs (a, b) for p = 113, input tokens `a b =`, label (a ∘ b) mod p for
  ∘ ∈ {a + b, a − b, a² + ab + b²}. Generated in code (`grok/data.py`), no download. Per seed, a fraction f of the
  pairs (default 0.3) is used for training; the rest is split 50/50 into **validation** (used only to select
  hyper-parameters and for early stopping) and **test** (all reported numbers).
- **Model.** One-layer decoder-only transformer as in Nanda et al. (2023): d_model = 128, 4 heads, ReLU MLP with
  d_mlp = 512, learned positional embeddings, no LayerNorm, prediction at the last position; 226,688 parameters.
  E2 varies d_model ∈ {32, 64, 128, 256} (d_mlp = 4·d_model) and depth (1 or 2 layers).
- **Training.** Full-batch AdamW, lr 1e-3, β = (0.9, 0.98), weight decay 1, 10-step linear warm-up, up to 40k steps
  (20k for tuning, 8k for the λ extension). Runs stop early once validation accuracy has stayed ≥ 99% for 1–2k
  steps (not in the baseline E0, which runs the full budget). Never-reached thresholds are reported as "> budget".
- **Accelerators.** Grokfast-EMA (Lee et al. 2024): g ← g + λ·EMA_α(g); selected α = 0.9, λ = 5. Norm constraint
  (Liu et al. 2023): weight decay 0, after every step all weights are rescaled to r × their initial total norm;
  r = 0.8 selected on the first grid, r = 0.85 on the finer one. Selection on validation only
  (`select_e4.py` → `configs/e3_choice.json`).
- **Seeds.** 3 seeds per configuration in E1, E2, E5; 5 seeds in E0, E3, E3b; the seed fixes initialisation and
  data split (E6 varies them separately).
- **Compute.** One Apple M3 laptop (16 GB): ≈ 9 ms per model-step on MPS; ≈ 26 hours for all 249 runs. Many
  independent models train as one vectorised ensemble (a leading member dimension on every parameter), so a whole
  grid of seeds and hyper-parameters runs in one process. Runs on CUDA, MPS or CPU (`--device`, default: auto).

## Reproducing the experiments
| command | what | time on Apple M3 |
|---|---|---|
| `python run.py E0` | baseline, 5 seeds, checkpoints every 1k steps | 40 min (MPS) |
| `python run.py E4 && python select_e4.py` | tune Grokfast / norm constraint on validation → `configs/e3_choice.json` | 1.9 h (MPS) |
| `python run.py E4b E4c` | grid extensions (larger Grokfast λ; finer norm ratios) | 5.2 h (CPU) |
| `python run.py E1` | weight decay × training fraction (75 runs) | 7.0 h (MPS) |
| `python run.py E2` | model width / depth | 3.1 h (mostly CPU) |
| `python run.py E3` | method comparison, 5 seeds | 2.3 h (MPS) |
| `python run.py E3b` | norm constraint r ∈ {0.85, 1.0, 1.2}, 5 seeds | 1.0 h (MPS) |
| `python run.py E5` | subtraction and a² + ab + b² | 4.1 h (MPS) |
| `python run.py E6` | init seed × data-split seed: what fixes the key frequencies | 31 min (MPS) |
| `python analysis_mechanism.py` | Fourier concentration of the logits, restricted / excluded loss, frequency overlap → `runs/*/mechanism.json`, `runs/E6/*.json` | ~1 min |
| `python make_figures.py E0 E0_progress E1 E2 E3 E4 mech` | all figures → `figures/` | ~1 min |

Finished groups are skipped when a command is re-run; `python run.py E1 --dry` lists the runs of an experiment.
E0, E1, E3, E3b, E4, E5, E6 and E2 (2 layers) ran on Apple MPS; E2 (1-layer widths), E4b and E4c on CPU. Results
differ by about 10% in grokking time between devices (floating-point non-determinism), so single-seed timings are
not meaningful; compare medians over seeds.

## Saved results
Every run writes `runs/<EXP>/<group>/members/<name>.json` (configuration, t_mem, t_grok, final metrics, device) and
`<name>.npz` (learning curves every 50 steps and the embedding Fourier spectrum every 250 steps). Final weights
(`.pt`) are kept for E0, E2 (d = 128, 1 layer), E3, E3b and E6, which the mechanism analysis needs; the E0
progress measures are cached in `runs/E0/base/progress.npz` (the intermediate checkpoints are not committed).

## Code
- `grok/data.py` — modular-arithmetic datasets; per-seed train / validation / test split.
- `grok/model.py` — 1- or 2-layer transformer, vectorised over an ensemble of independent models.
- `grok/optim.py` — AdamW (matches `torch.optim.AdamW`), Grokfast-EMA, weight-norm constraint, all per member.
- `grok/train.py` — training loop with evaluation, early stopping on validation, removal of finished members.
- `grok/metrics.py`, `grok/progress.py` — accuracy / loss, Fourier embedding spectrum, restricted / excluded loss.
- `grok/results.py` — loading saved runs.
- `tests/test_ensemble.py` — the vectorised forward pass equals an independently written transformer, AdamW equals
  `torch.optim.AdamW`, a model trained inside an ensemble equals the same model trained alone, splits are disjoint.

## References
- Power et al. 2022, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*.
- Nanda et al. 2023 (ICLR), *Progress Measures for Grokking via Mechanistic Interpretability* — architecture,
  hyper-parameters and progress measures.
- Liu, Michaud & Tegmark 2023 (ICLR), *Omnigrok: Grokking Beyond Algorithmic Data* — norm constraint.
- Lee et al. 2024, *Grokfast: Accelerated Grokking by Amplifying Slow Gradients* — Grokfast-EMA.

## Acknowledgements
All code was written for this project; no external code was copied. We used Claude (Anthropic), an LLM coding
assistant, for writing code, running experiments and analysing results; the correctness of the core components is
checked by the unit tests in `tests/`.
