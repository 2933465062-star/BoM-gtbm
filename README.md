# Truth-Anchored Candidate Selection (gtbm)

A diagnosis-driven training-time correction for discrete-token autoregressive video world models.

Manuscript: [`paper/BoM_paper_v2_en.md`](paper/BoM_paper_v2_en.md) (English, PDF alongside) · [`paper/BoM_中文论文_v2.md`](paper/BoM_中文论文_v2.md) (中文版).

## The claim

Best-of-K is the usual way to trade compute for quality in discrete video world models: sample K trajectories, keep the one the model itself likes best. The scoring rule is the weakness. In a candidate pool, token log-likelihood ranks candidates at **ρ = −0.20** against pixel error and picks the pixel-best candidate **31%** of the time at K=8 — the signal is dominated by how sharp the conditional distributions are, not by whether the frame lands near the truth.

So we score what the benchmark scores. During fine-tuning, each step draws **K=2** candidates from one context, measures their pixel error over the first **NF=8** predicted frames against the ground truth, keeps the argmin, and applies the usual cross-entropy update **only to that sequence**. Architecture, sampling and inference stay untouched; no reward model is introduced. The acceptance function is the evaluation metric itself, computed in pixel space, so there is no proxy to keep honest.

## Headline numbers

BAIR 64×64, 1→15 frame horizon, 256 test clips, one sampling protocol (seed `777+idx`, temp 1.0, top_k 100). PSNR is the mean over predicted frames.

| arm | what it is | PSNR (dB) | 10× FVD |
|---|---|---|---|
| base | public iVideoGPT BAIR checkpoint | 12.631 | 79.310 |
| bm-600 | selects by own likelihood (the thing we replace) | 13.658 | 79.304 |
| tf-2k | **equal-step control**: pure continued training, no selection | 13.035 | 83.805 |
| **gtbm-2k** | this method | **13.916** | **78.201** |

- **+0.88 dB and 5.60 FVD over the equal-step control** at 2000 steps. Extra training alone buys nothing (−0.015 dB against its own 600-step parent); selection buys the rest.
- bm restores the drift created by continued training back to the base level (83.966 → 79.304 against a base of 79.310) and stops there: the most likely sample is the most typical sample.
- **600-step gain replicates over three seeds**: +0.65 ± 0.04 dB.
- **Second architecture** (MaskGIT-style masked token model, same tokenizer and protocol): +0.037 dB, p = 0.36 — neutral, reported as such.
- **Second dataset** (RoboDesk): base 14.842 → tf 15.789 → gtbm 16.227, i.e. +1.39 dB over base and +0.44 dB over the compute-matched control.
- **Objective-form control**: standard DPO on the identical oracle preference pairs converts only +0.07 / +0.38 dB (600 / 2000 steps), so the gain is not "truth information" but the form of the update on the pixel-selected sequence.
- **Metrics that never enter the objective move with it**: +0.046 SSIM / −0.031 LPIPS over the equal-step control (248/256 and 233/256 clips).
- **Cost**: 40× teacher forcing at K=2; 19× for ~70% of the gain when selection is applied to every other batch. K=4 lands inside the run-to-run spread (3.4× step time), so K=2 is the operating point. 100× FVD is neutral.

## Layout

```
paper/                 manuscript (EN + 中文, md/pdf/docx), figures, raw eval json
  figs/  figs_cn/      figures, English and Chinese labels
  results/             one json per arm — the numbers above are read straight from here
bm_gtbm.py             gtbm fine-tuning: K candidates, pixel-truth argmin, CE on the winner
bm_scale.py            the tf / bm arms under the same protocol (BM_MODE = tf | bm)
bm_pref.py             DPO control on oracle (ground-truth) preference pairs
diag_probe.py          pool diagnosis: per-candidate log-likelihood vs pixel MSE, no training
eval_iqa.py            PSNR / SSIM / LPIPS over 256 clips, per-frame
fvd256_pair.py         FVD with a paired 256-clip protocol
fvd_gtbm.py            10× FVD (2560 generated clips)
robo_gtbm.py           RoboDesk replication (same algorithm, K=1 is the pure-continued control)
robo_tf.py             RoboDesk equal-step control
mgpt_model.py          MaskGIT-style masked token model (second architecture)
mgpt_train.py          train it from scratch on BAIR 64×64
mgpt_arms.py           tf / bm / gtbm arms on that base
plot_figs.py           regenerates the paper figures from the stored json
ivideogpt/ mbrl/ configs/ inference/   upstream iVideoGPT code (tokenizer, transformer, envs)
```

## Not in this repository

Weights (`pretrained_models/`, 2.9 GB), datasets (`datasets/`) and all rollouts (`outputs/`, 19.6 GB) are excluded — GitHub is not a checkpoint store. The starting point is the public `thuml/ivideogpt` BAIR act-free 64×64 checkpoint plus the preprocessed BAIR and RoboDesk64 splits. Every script reads them through a `ROOT` / dataset-path constant at the top of the file; patch that line and it runs.

## Reproduce

```bash
pip install -r requirements.txt

# BAIR, gtbm arm (2000 steps)
GT_STEPS=2000 GT_K=2 GT_NF=8 GT_BATCH=4 GT_LR=1e-5 GT_TAG=gtbm2k python bm_gtbm.py

# the equal-step control
BM_MODE=tf BM_STEPS=2000 BM_TAG=tf2k python bm_scale.py

# the arm we replace
BM_MODE=bm BM_STEPS=600 BM_TAG=bm600 python bm_scale.py

# evaluation, all arms in one pass
EV_N=256 EV_ONLY=base,tf2k,gtbm2k python eval_iqa.py
python fvd_gtbm.py
```

The `.ps1` files in the root are the launch chains actually used for the runs behind the paper (two-GPU splitting, per-arm chains, FVD follow-ups), kept as the record of what was executed.

## Attribution

The base model, tokenizer and training stack are [iVideoGPT](https://github.com/thuml/iVideoGPT) (NeurIPS 2024, THUML @ Tsinghua), MIT licensed — `LICENSE` is theirs and stays. Everything specific to this work (the diagnosis probe, the gtbm objective, all controls, the MaskGIT arm, the RoboDesk protocol, the evaluation and figure scripts) is new. The upstream README is kept as `README_iVideoGPT_upstream.md`.

## Citation

Manuscript under submission. Citation entry will be added here once it is public.
