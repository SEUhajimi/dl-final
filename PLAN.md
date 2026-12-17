# Project 3 — Experiment plan (Grokking)

Deadline: **report + GitHub repo, Dec 22, 23:59 ET** (≤ 8 pages incl. figures/citations).
Grading: question 2 · method & independent investigation 3 · experiments 4 · analysis 3 · implementation 4 · code/repro 4.
Overlap: proj2 report is due Dec 15 → proj3 days 1–3 are setup + cheap runs only.

## Research question
**What sets the length of the grokking delay, and do methods that shorten it all work the same way?**

Working hypothesis (from Nanda et al. 2023, Liu et al. 2023 "Omnigrok"): the network first finds a high-norm
memorizing solution; weight decay slowly pushes it to a low-norm generalizing (Fourier) circuit, and the delay is
roughly the time this takes. Predictions we can test:
1. Delay shrinks as weight decay grows (≈ ∝ 1 / (lr · wd)) and as the training fraction grows; no wd → no grokking (or very late).
2. Constraining the weight norm from the start (Omnigrok) removes most of the delay.
3. Grokfast (Lee et al. 2024, slow-gradient amplification) speeds grokking up — **open question we investigate:**
   does it reach the *same* circuit (same weight norm, same sparse set of Fourier frequencies) by a faster route,
   or a different solution? Does it still need weight decay?

## Setup (baseline = Nanda et al. 2023)
- Task: `a + b mod p`, p = 113, all p² pairs. Input tokens `a b =`, predict at `=`.
- Split: train fraction f (default 0.3); the held-out pairs are split 50/50 into **val** (choosing method
  hyperparameters, e.g. Grokfast α, λ) and **test** (all reported numbers). Fixed split seed per data seed.
- Model: 1-layer transformer, d_model 128, 4 heads, d_mlp 512, ReLU, learned positions, no LayerNorm (~0.2M params).
- Training: full batch, AdamW lr 1e-3, β = (0.9, 0.98), wd 1.0, 10-step warmup, up to 30k steps.
- Metrics, logged every 50 steps: train/val/test loss + acc, total weight norm, Fourier sparsity of the
  embedding (fraction of norm in top-k frequencies, number of key frequencies), for the best runs also
  Nanda's restricted / excluded loss.
- Derived: **t_mem** = first step train acc ≥ 99 %; **t_grok** = first step test acc ≥ 95 %;
  **delay** = t_grok − t_mem. Runs that never grok are reported as censored (> cap), not dropped.
- Seeds: 3 per config (model init + data split), mean ± std; 5 for the headline comparison.

## Experiments
| # | experiment | grid | purpose / task in the PDF |
|---|---|---|---|
| E0 | **reproduce grokking** | baseline, 5 seeds | Task 1: curves (log-step axis), weight norm, Fourier spectrum before/after |
| E1 | **controlled #1: weight decay × data** | wd ∈ {0, 0.1, 0.3, 1, 3} × f ∈ {0.2, 0.3, 0.4, 0.5, 0.7}, 3 seeds | phase diagram of t_grok / delay; tests prediction 1 |
| E2 | **controlled #2: model size** | d_model ∈ {32, 64, 128, 256} (and 1 vs 2 layers), 3 seeds | does capacity change the delay? |
| E3 | **extension: accelerators** | baseline · Grokfast-EMA · weight-norm constraint (Omnigrok) · Grokfast + wd=0 · norm constraint + wd=0 | Task 2: speed-up *and* mechanism — compare norm trajectories and final Fourier circuits |
| E4 | Grokfast sensitivity | α ∈ {0.9, 0.95, 0.98, 0.99} × λ ∈ {0.5, 1, 2, 5} on val | fair tuning; shows where it fails / diverges |
| E5 | transfer to a harder task | `a² + ab + b² mod p` (and/or division) with the E3 methods | does the ranking hold outside addition? |
| F | failure cases & limitations | collect from E1–E5 | non-grokking regions, Grokfast instabilities, slingshot spikes, wrong-circuit runs |

Fairness: same steps budget and same model for every method; Grokfast hyperparameters picked on **val** only;
report wall-clock per step as well (Grokfast/norm constraint cost a little extra).
Cut order if short on time: E5 → 2-layer part of E2 → E4 grid size.

## Implementation
- Own small codebase, no external grokking code (acknowledge papers + Claude in the README/report).
- **Ensemble-batched training**: E independent models (different seeds / wd / lr) stored as stacked weights
  `[E, …]`, one forward pass via `einsum`. Own AdamW with per-member lr / wd tensors; Grokfast and the norm
  constraint are elementwise / per-member too. → a whole row of the E1 grid trains in one process.
- Layout:
  - `grok/data.py` (pairs, splits), `grok/model.py` (ensemble transformer), `grok/optim.py` (AdamW, Grokfast,
    norm constraint), `grok/metrics.py` (acc, norms, Fourier), `train.py` (config → `runs/<name>/metrics.parquet|json`)
  - `configs/*.yaml` one per experiment, `run_all.sh`
  - `analysis.ipynb` (executed, saved) + `make_figures.py` → `figures/`
  - `README.md`: setup, commands to reproduce every figure, compute used.
- Unit checks before real runs: ensemble of E models == E separate single models (same seed → same loss);
  baseline reproduces Nanda's curve shape (memorize ≈ 1–2k steps, grok ≈ 10–15k steps).

## Compute
- Local Apple M3 (16 GB): model is tiny, full batch ≈ 3.8k examples → CPU/MPS is enough for E0, debugging,
  and probably most of E1–E3 with ensemble batching. Measure steps/s first.
- If the grid is too slow locally: rent one GPU (AutoDL / Colab / NYU HPC) for E1 + E2 only, same scripts.

## Timeline (actual)
| date | work |
|---|---|
| Dec 13–14 | env, codebase, unit tests, E0 |
| Dec 14–15 | E4 tuning, E3 method comparison, E1 grid (overnight) |
| Dec 15–16 | E2, E4b/E4c grid extensions, E5, E6, mechanism analysis, E3b; figures; report draft |
| by Dec 22 | team writes the final report, submits PDF on Brightspace |

## References (to read / cite)
- Power et al. 2022, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*.
- Nanda et al. 2023 (ICLR), *Progress Measures for Grokking via Mechanistic Interpretability*.
- Liu, Michaud, Tegmark 2023 (ICLR), *Omnigrok: Grokking Beyond Algorithmic Data*.
- Liu et al. 2022 (NeurIPS), *Towards Understanding Grokking: An Effective Theory of Representation Learning*.
- Lee et al. 2024, *Grokfast: Accelerated Grokking by Amplifying Slow Gradients*.
- Prieto et al. 2025 (ICLR), *Grokking at the Edge of Numerical Stability* (softmax collapse; related work / optional).
- Thilak et al. 2022, *The Slingshot Mechanism* (for failure-case discussion).

## Status log
- **Dec 14** — codebase + unit tests (ensemble == single models, AdamW == torch) done. Measured speed on M3/MPS:
  ~9 ms per model-step (≈ 110 model-steps/s) → everything runs locally, no GPU rental.
- **E0 done** (5 seeds, 40k steps, 40 min): t_mem = 150 steps for all seeds; t_grok(95% test) = 4.2k–10.0k
  (mean ≈ 7.3k). Weight norm 42 (init) → 60 (memorised, ~step 200–1000) → ~35 after grokking. Final embeddings use
  4–5 key frequencies. Restricted loss falls / excluded loss rises before test loss drops (matches Nanda et al.).
  Post-grok loss spikes (float32, softmax-collapse-like) → failure-case material.
- Overnight queue `queue_night1.sh`: E4 → select_e4 → E3 → E1 → E2 → E5.
- **E4 done** (val-only selection → `configs/e3_choice.json`): Grokfast best α=0.9, λ=5 (≈1.8k steps vs ≈6.3k baseline on
  the same 2 seeds; best at the grid edge → E4b with λ ∈ {10, 20}). α=0.99, λ=5 is unstable (accuracy collapses after
  grokking). Norm constraint (wd=0): ratios ≤ 0.6 × init norm cannot even fit the training set; 0.8 works for 1/2 seeds
  → E4c finer sweep 0.7–1.2.
- **E3 done** (5 seeds, 40k budget): wd0 never groks (norm grows to ~92, dense spectrum); wd1 4.0–9.4k;
  Grokfast+wd1 1.25–2.1k (~4×, NOT 50×), same end state (norm ~37, 6–8 key freqs); **Grokfast+wd0 groks 4/5 at
  18–25k with norm 100–200 and a dense embedding spectrum (34–46 freqs) → a different solution?** — needs mechanism
  check (logit Fourier sparsity / restricted loss / neuron frequencies). Norm constraint 0.8: 3/5 grok at ~350 steps
  (no delay at all), 2/5 stuck at ~85% test (failure case).
- E2 d128_L2 moved from CPU to the MPS queue (CPU took 36 min / 3k steps). E4b, E4c run on CPU.
- **Mechanism check (`analysis_mechanism.py`, final E3 weights):** logit-level Fourier concentration (share of centred
  logit energy on the top-5 (a+b)-frequencies): wd1 0.81, Grokfast+wd1 0.89, normcon 0.95, **Grokfast+wd0 0.63–0.79
  with restricted loss ≈ 0** → Grokfast without wd DOES build the Fourier circuit; its embedding looks dense because
  nothing cleans up the large memorisation components (norm 170, excluded loss ~1e4). I.e. wd is needed for the
  *cleanup*, not for circuit formation.
  Top-5 logit frequencies, Jaccard with AdamW-wd1 of the same seed (chance 0.05): Grokfast-wd1 0.44, Grokfast-wd0 0.47,
  even non-grokking wd0 0.33, normcon 0.14 → frequency choice is largely fixed by seed (init and/or split);
  accelerators keep it, the norm constraint (rescaled init) less so.
- Candidate **E6**: separate init seed and data seed (same init / different split vs. different init / same split)
  to test what fixes the key frequencies ("grokking tickets", Minegishi et al. 2023 — check citation).
- **Paused Dec 14 (user request).** Done: E0, E2 (d32/64/128/256, 1 layer), E3, E4. Not done: E1 (all 5 fractions),
  E2 d128_L2, E4b, E4c, E5, E6 (partial E1/f0.2 and E4b dirs deleted). Resume: `caffeinate -is ./queue_next.sh > logs/next.out 2>&1`
  (≈ 8–10 h; E5 still uses the E4 choice — re-run `select_e4.py` after E4b/E4c and decide whether E3's Grokfast /
  normcon members need a re-run).
- **Dec 15** E1 f0.2: only wd=3 groks (3/3, 26–37k), wd=1 1/3, wd ≤ 0.3 none within 40k. E1 f0.3: median t_grok
  wd 0.3 → 17.5k, 1 → 6.3k, 3 → 1.75k (≈ ∝ 1/wd); wd 0.1 1/3; wd 0 none.
- **E4b done (8k budget)**: λ=10/20 at most ~8% faster than λ=5 (best α=0.9 λ=10: 1.63k vs 1.78k) but val acc oscillates
  down to ~0.90 after grokking → speed-up saturates at λ≈5. `select_e4.py` now selects from E4 only by default
  (extensions = robustness check; `--with-ext` to include). E3 choice unchanged.
- **E4c done**: r ≤ 0.8 → one of two seeds cannot fit the training set (underfit, train acc 0.48–0.88) — this is
  also what the 2 failing E3 normcon seeds were; r = 0.85–1.0 → both seeds generalise at 300–1050 steps (no delay);
  r = 1.2 → memorise at 200 steps, then grok late (18k) or not at all → the delay comes back at large norm (Omnigrok's
  picture: too small = underfit, right = immediate generalisation, too large = memorise + delay).
  E4's r=0.8 sat at the edge of the feasible region (coarse grid). **E3b** (CPU): r ∈ {0.85 (val-selected from
  E4+E4c), 1.0, 1.2} × 5 seeds.
- E1 f0.4: median t_grok wd 0.1/0.3/1/3 = 20.3k/6.6k/1.35k/450; f0.5: 5.95k/1.75k/500/300, wd0 partial
  generalisation (test 68–81%).
- **E2 done**: d128 2-layer memorises faster (100 steps) but groks at 5.4–7.5k ≈ 1-layer → width, not depth, sets the delay.
- **E6 done** (4 init seeds × 4 data seeds, all grok): Jaccard of top-5 logit frequencies — same init & data but
  different hardware (E0 MPS vs E2 CPU, seeds 0–2) 0.70; same init+data, Grokfast vs AdamW (E3) 0.44–0.47; same init
  only 0.10; same data only 0.13; neither 0.04 (chance 0.05). → key frequencies are fixed by the *combination* of
  init and data, not by either alone (refines the "grokking ticket" view).
- E3b moved to MPS after E5 (CPU: 13 min / 1k steps).
- **E3b done** (5 seeds): norm constraint r=0.85 groks 5/5 at 300–750 steps (no delay), r=1.0 at 450–900,
  r=1.2 at 1.95k–29.9k (median 7.45k) → delay grows with the constrained norm.
- **All experiments finished (Dec 16)**, ≈26 h of compute in total; figures regenerated from `runs/`. A report draft
  (AAAI-21 format) is in `report/`; the team writes the final report.
