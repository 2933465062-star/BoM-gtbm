# Truth-Anchored Candidate Selection: A Diagnosis-Driven Training-Time Correction for Discrete Video World Models

**Abstract**　In discrete-token autoregressive video world models, Best-of-K is the standard way to trade compute for quality: sample K trajectories from one context and keep the one the model itself "likes" best. That scoring rule is the weak point, and we replace it. **Truth-anchored candidate selection (gtbm)** scores the K candidates by their pixel error against the true future, keeps the argmin and applies the usual cross-entropy update to that sequence — architecture, sampling and inference untouched, no reward model introduced. Why the model's own likelihood cannot do this job is measured rather than argued: within a pool the two orderings correlate at ρ = −0.20, the likelihood-best candidate is the pixel-best only 31% of the time at K=8, and training on that choice raises PSNR from 13.050 to 13.658 dB while pulling 10× FVD back to exactly the base level (79.304 vs 79.310) and stopping there. Under an equal-step budget gtbm gains +0.88 dB and 5.60 FVD at 2000 steps (83.805 → 78.201); the 600-step gain replicates across three seeds (+0.65 ± 0.04 dB). Equal-step and equal-wall-clock controls attribute the gain to selection rather than to extra optimization, and a published preference objective applied to the same pairs converts only +0.07/+0.38 dB. The distributional improvement holds at 10× FVD and is neutral at 100×, and the gain carries to SSIM and LPIPS, which never enter the objective (+0.046 SSIM, −0.031 LPIPS over the equal-step control, 248/256 and 233/256 clips).

**Keywords**　video world models; discrete tokens; Best-of-K; rejection-sampling fine-tuning; Fréchet Video Distance; fidelity

---

## 1　Introduction

Video world models aim to predict future frames given a short context. In the discrete-token family — a VQ-style tokenizer plus an autoregressive Transformer — the standard decoding recipe is ancestral sampling with temperature and top-k truncation. An appealing idea is to convert compute into quality by drawing K complete trajectories and keeping one of them according to some score (Best-of-K, BoK). It is the video analogue of Best-of-N in language models, attractive because it requires neither a reward model nor additional labels.

The scoring rule is where this practice fails. With the model's own likelihood as the score (denoted bm), 600 fine-tuning steps raise PSNR from 13.050 to 13.658 dB and pull the 10× FVD back from 83.966 to 79.304 — and the base is 79.310. It restores, but it does not improve: the distribution stops at the base and never moves closer to the data. Measuring the pools rather than guessing (§4.13) gives the reason: token log-likelihood states the model's confidence in its own output, dominated by how sharp the conditional distributions are rather than by pixel accuracy, so within a pool it ranks candidates at ρ = −0.20 and picks the pixel-best one 31% of the time at K=8. Picking the most likely sample is therefore approximately picking the most typical sample — which explains both why it blocks drift and why it cannot push fidelity past the base. Once that is established, the design of the fix follows directly: score what the benchmark scores.

The remedy studied here is to score candidates with the quantity we actually care about: the pixel distance between a candidate and the true future. During fine-tuning, each step samples K=2 candidates from the same context, measures their pixel error over the first NF=8 predicted frames against the ground truth, keeps the smaller one, and applies the gradient update only to that sequence. This is rejection-sampling fine-tuning whose acceptance function comes from the task metric instead of the model's own density; we call it **truth-anchored candidate selection** (gtbm).

The distance from RAFT and ReST is not cosmetic. Both of those methods score candidates with a scalar reward that is either learned or reused, and then optimize the model against that score; the score is a proxy, and the whole difficulty of those methods is keeping the proxy honest. Here the acceptance signal is the evaluation metric itself, computed in pixel space on exactly the frames the benchmark scores, so there is no proxy to keep honest and no reward model to tune. The price is that the signal exists only during training, which is why we present this as a diagnosis plus a training-time correction rather than an inference-time sampler. The diagnosis is the part we consider primary: token likelihood is structurally misaligned with pixel fidelity in discrete video models — it sums thousands of conditional log-probabilities and is therefore dominated by how sharp the model's distributions are, not by whether the decoded frame lands near the truth — which predicts a proxy that is at best weak at the precision selection requires, and we measure exactly that in §4.13 (within-pool correlation −0.20, 31% agreement at K=8). If that diagnosis holds — and we test it rather than assume it — the space of sensible scoring signals collapses to "use the metric you will be judged on", and gtbm is the minimal instantiation of that principle.

The central empirical question is whether the observed gain comes from the selection mechanism or merely from the fact that each step is more expensive and thus amounts to more training. We answer it with an equal-step control: a pure continued-training trajectory (tf2k) starts from the same 600-step checkpoint and trains 1400 further steps with no candidate selection at all. The control lands at 13.035 dB, against 12.631 dB for the base and 13.916 dB for gtbm. Extra training alone buys nothing (−0.015 dB relative to its 600-step parent), while the selection signal contributes +0.88 dB on top of the control. To check that this is not an artifact of BAIR, we repeat the comparison on RoboDesk with the same protocol: gtbm again leads the base by +1.39 dB and the compute-matched control by +0.44 dB (Section 4.5).

Our contributions are:

1. **The diagnosis, measured on the pool rather than inferred from the outcome.** Within a candidate pool, token log-likelihood is only weakly related to pixel error (Spearman −0.20), the likelihood-best candidate coincides with the pixel-best 31% of the time at K=8, and likelihood selection recovers 41% of the oracle gain; fine-tuned as an objective, the same signal restores continued-training drift to the base level (10× FVD 83.966 → 79.304 against a base of 79.310) and stops there. The ceiling is set by the precision of the scoring signal, not by the number of candidates (§4.13).

2. **A minimal correction, with controls that separate it from extra optimization and from truth information as such.** gtbm changes only which sequence receives the gradient — architecture, inference and sampling stay untouched, and no learned reward model is introduced. It gains +0.88 dB and 5.60 FVD (83.805 → 78.201) over an equal-step control at 2000 steps, and +0.65 ± 0.04 dB over three seeds at 600 steps. An equal-wall-clock control and a published preference objective on identical candidate pairs (+0.07/+0.38 dB) place the gain in the form of the update on the pixel-selected sequence.

3. **The cost and the operating range, quantified.** The method buys its gain at K=2 and saturates there (K=4 lands inside the run-to-run spread at 3.4× the step time); equal sampling budgets give equal results, so the split between K and steps is not a free parameter; 10× FVD improves by 5.60 while 100× is neutral; the direction replicates on a second architecture, a second dataset and three seeds; and the price is 40× teacher forcing, or 19× for seventy percent of the gain when selection is applied to half of the batches.

---

## 2　Related Work

**Discrete video world models.** VideoGPT discretizes video into tokens with a VQ-VAE tokenizer and models them with an autoregressive Transformer; iVideoGPT introduces a compressive tokenizer and an action interface so that the model can roll out interactively. IRIS, Genie and the Dreamer family advance the same problem from the angles of sample efficiency, interactive generation and latent dynamics. Our base model is the public iVideoGPT BAIR act-free 64×64 checkpoint, and all numbers in this paper are measured under its protocol, which keeps them comparable.

**Best-of-N and rejection sampling.** Best-of-N with a verifier is standard in language modeling, and self-consistency aggregates reasoning traces by majority vote. Both replace the model's own density with an external or aggregate signal. Closest to our work is the family that fine-tunes on self-selected samples (RAFT, ReST); the difference is that we anchor the score to ground-truth pixels rather than to a learned or self-consistency-derived score. Work on reward-model over-optimization also warns that when the scorer is misaligned with the optimized objective, more candidates cause more drift — precisely the phenomenon we observe for bm and that is amplified for tf2k.

**Metrics for video prediction.** FVD compares the distribution of generated clips with that of real clips in I3D feature space; PSNR/SSIM measure per-frame fidelity, and LPIPS measures perceptual similarity. The two families can diverge, and our results are an instance of that divergence: one method can raise PSNR without moving FVD at all (bm), while another improves both at 10× (gtbm).

---

## 3　Method

### 3.1　Base model and candidate generation

The base model is a discrete-token autoregressive video model with a compressive VQ tokenizer, operating at 64×64 resolution with a one-frame context and 15 predicted frames. Candidates are drawn with the standard recipe: temperature 1.0, top-k 100, ancestral sampling. The K candidates share the context and differ only in their noise.

### 3.2　Two scoring signals

Decode the K candidates back to pixel space, denoted x̂(1), …, x̂(K), and let x be the ground-truth future. We compare two scores:

- **bm (model likelihood)**: the sum of token log-probabilities of a candidate under the current model. This is the natural Best-of-K score and needs no ground truth.
- **gtbm (truth-anchored)**: the mean squared pixel error of a candidate against the true future over the first NF=8 predicted frames, averaged over channels and pixels. For the k-th candidate, s_k = 1/(NF·C·H·W) · Σ_{t≤NF} ‖x̂_t⁽ᵏ⁾ − x_t‖², where C, H and W are the number of channels, height and width. It requires the true future, which is available at training time but not at inference; gtbm is therefore a **training-time mechanism**, not an inference-time sampler.

### 3.3　Training procedure

Each optimization step: (i) condition on the ground-truth context and sample K candidates from the current model; (ii) score each candidate with the chosen signal; (iii) keep the argmin (gtbm) or the argmax (bm); (iv) compute the standard autoregressive cross-entropy on that sequence and take one gradient step. Everything else — batch size 4, learning rate 1e-5, optimizer, data order — is identical across arms, so any difference is attributable to the scoring signal.

The cost is explicit: gtbm takes 7.7 s per step against 0.19 s per step for ordinary teacher forcing, about 40× more; at K=4 it is 26.1 s per step. This is the price of the mechanism itself, and we report it rather than hide it.

![Figure 1|14.6](figs/fig1_method.png)

*Figure 1　One training step of truth-anchored candidate selection. Ground truth is used for scoring during training only; at inference the model is identical to the base.*

### 3.4　Why likelihood is a low-precision fidelity proxy

For a discrete model, the log-probability of a trajectory is the sum of thousands of token log-probabilities, dominated by the sharpness of the model's conditional distributions rather than by whether the decoded pixels land near the ground truth. Two failure modes follow. First, a candidate can win by being "blandly easy" — low entropy, blurry, safe. Second, the model's confidence tends to be highest where it recites a learned prior, including its systematic errors — an expectation we motivate here but do not test directly; the probe in §4.13 tests its consequence, not the mechanism. Pixel error has neither pathology: it is measured in the space where the metric is computed, and it is on the same scale as the PSNR we report. The argument predicts a signal that is at best weakly related to pixel accuracy, and §4.13 measures exactly that: within a candidate pool the two orderings correlate at −0.20, and the likelihood-best candidate is the pixel-best only 31% of the time at K=8.

---

## 4　Experiments

### 4.1　Setup

The data is BAIR robot pushing, act-free, 64×64, one context frame and 15 predicted frames. Evaluation uses 256 test videos with a per-video fixed seed (777 + video index), temperature 1.0 and top-k 100. Metrics are the mean PSNR over the 15 predicted frames (with at-5 / at-10 / at-15) and FVD under two generation budgets: 10 generations per video (10×, 2560 generated clips in total) and 100 generations per video (100×, 25 600 generated clips against 256 real clips).

All models start from the public base checkpoint (step 70 000). The 600-step arms are fine-tuned from that checkpoint; the 2000-step arms continue for a further 1400 steps from their own 600-step checkpoints. Each arm is therefore compared only with arms that share its starting point and step budget.

Arm names carry the signal and then the budget. Base is the public checkpoint; tf is teacher forcing with no selection; bm is Best-of-K scored by the model's own likelihood; gtbm is truth-anchored selection. A trailing number is the number of fine-tuning steps (2k = 2000), except for tf100, tf10 and bm10, where it is the fraction of training data used (all three run 600 steps).

The second dataset is RoboDesk: seven tabletop manipulation tasks (pushing a block, opening a drawer, opening a sliding door, and so on), 64×64, the same one-frame context and 15 predicted frames, collected in two batches (noise1/noise2). Training uses 31 500 clips and validation 3 500; evaluation takes the first 256 validation clips, with the same per-video seed, temperature 1.0 and top-k 100 as BAIR. Only the dataset changes; no hyperparameter is retuned. We report PSNR only on this dataset, for the reason given at the end of Section 4.5.

### 4.2　Main results on BAIR: PSNR

**Table 1　PSNR (dB) on 256 test videos**

| Arm | Steps | Scoring signal | Mean PSNR | at-5 | at-10 | at-15 |
|---|---|---|---|---|---|---|
| Base | 70k (official) | — | 12.631 | 12.89 | 11.81 | 11.33 |
| tf100 | 600 | none (teacher forcing) | 13.050 | 13.28 | 12.40 | 12.01 |
| tf10 | 600 | none | 13.052 | 13.31 | 12.38 | 11.95 |
| bm10 | 600 | likelihood | 13.591 | 13.74 | 13.01 | 12.52 |
| bm600 | 600 | likelihood | 13.658 | 13.81 | 13.05 | 12.64 |
| gtbm | 600 | ground-truth pixels | 13.733 | 13.87 | 13.15 | 12.75 |
| gtbmNF4 | 600 | ground-truth pixels (NF=4) | 13.735 | 13.90 | 13.11 | 12.73 |
| gtbmK4 | 600 | ground-truth pixels (K=4) | 13.782 | 13.92 | 13.21 | 12.82 |
| gtbm2k | 600+1400 | ground-truth pixels | **13.916** | 14.02 | 13.35 | 13.02 |
| tf2k | 600+1400 | none | 13.035 | 13.27 | 12.39 | 11.95 |

*Note: at-k is the mean PSNR over the first k predicted frames. Two suffix conventions are used: in tf100 / tf10 / bm10 the number is the fraction of training data (100% and 10%, all for 600 steps), tf100 being the arm that also serves as the starting point of pure continued training and as the equal-step control; in bm600 and gtbm2k the number is the number of fine-tuning steps (600 and 2000, both on the full data); gtbm is the default 600-step configuration, and gtbmNF4 / gtbmK4 are its NF=4 and K=4 variants.*

Three readings:

1. **Relative to the base**, fine-tuning alone is worth about +0.42 dB at 600 steps (12.631 → 13.050) and no more at 2000 steps (13.035).
2. **Relative to the equal-step control**, at the 2000-step budget gtbm leads by +0.88 dB (13.035 → 13.916) and bm by +0.62 dB (13.035 → 13.658); at the 600-step budget gtbm leads pure continued training by +0.68 dB and bm600 by only 0.075 dB. We test this main gap per video: over 256 videos it is +0.881 dB, 95% bootstrap CI [+0.775, +0.999], positive in 236, paired t = 15.2 (p ≈ 1e-37).
3. **Likelihood selection saturates early**: bm600 has already reached 13.658 at 600 steps, and even at an equal step count it does not reach the level of gtbm; giving the same mechanism another 1400 steps does not widen the gap either.

![Figure 2|14.6](figs/fig2_psnr_curve.png)

*Figure 2　PSNR versus prediction step for all arms (256 test videos). The truth-anchored arms lie above every baseline at almost every step; the 2000-step continued-training arm is nearly indistinguishable from its 600-step parent.*

### 4.3　Isolating the mechanism

**Table 2　The effect of 1400 extra steps at equal objective and equal starting point**

| Control | Extra steps | PSNR | ΔPSNR | 10× FVD | ΔFVD |
|---|---|---|---|---|---|
| tf100 → tf2k | +1400 | 13.050 → 13.035 | −0.015 | 83.966 → 83.805 | −0.161 |
| gtbm → gtbm2k | +1400 | 13.733 → 13.916 | +0.183 | 78.337 → 78.201 | −0.136 |

More optimization under the same objective leaves PSNR unmoved and does not repair the distribution either: relative to its own 600-step parent, FVD moves 83.966 → 83.805 (−0.16) and stays 4.49 above the base, where the earlier 600 steps had already left it. Relative to the base, both the 600-step and the 2000-step continued arms sit +4.66 and +4.49 worse. Whereas "extra optimization + truth-anchored selection" improves both (+0.18 dB, FVD 78.337 → 78.201). Compared at an equal step count, the total difference is +0.88 dB and −5.60 FVD (83.805 → 78.201). What produces the gain is the mechanism, not the compute; and without the mechanism, compute is wasted rather than merely neutral — 1400 additional steps neither recover fidelity nor undo the distributional drift incurred by the first 600. An equal-wall-clock control (Section 4.9) closes the remaining objection, namely that a 40× costlier step should be compared against simply training longer with the same budget.

### 4.4　FVD: 10× and 100×

**Table 3　FVD under two generation budgets**

| Arm | 10× FVD | 100× FVD |
|---|---|---|
| Base | 79.310 | 75.442 |
| Likelihood bm600 | 79.304 | not measured |
| Truth-anchored gtbm | 78.337 | not measured |
| Truth-anchored gtbmK4 | 78.298 | not measured |
| Truth-anchored gtbmNF4 | 79.291 | not measured |
| Truth-anchored gtbm2k | **78.201** | 75.696 |
| Continued tf100 | 83.966 | not measured |
| Continued tf2k | 83.805 | not measured |

At 10×, gtbm2k is 1.11 better than the base and 1.10 better than bm; the likelihood arm is indistinguishable from the base (79.304 vs 79.310). The pure continued-training control is 4.49 worse than the base and 5.60 worse than gtbm2k — but note where the damage is done: 1400 further steps move it only 83.966 → 83.805, so **the drift is incurred by the first 600 steps and extra compute does not repair it**, which is the clearest evidence that the signal rather than the compute is doing the work. More striking still, continued training degrades FVD from 79.310 to 83.966 (+4.66) in only 600 steps, so continuing to fine-tune the base on a small dataset causes marked distribution drift by itself; truth-anchored selection not only avoids the drift but pulls the distribution slightly closer (−0.97). Across three seeds that comparison is stable: 83.427 ± 0.692 for the control versus 78.538 ± 0.211 for gtbm, paired −4.889 ± 0.751 (§4.10).

At 100×, gtbm2k is 0.254 worse than the base; a subsampled bootstrap (32 resamples, 20 generations per video) gives a mean difference of −1.605 with interval [−8.085, +2.244], and 75% of the resamples favour gtbm. We therefore describe the 100× result as **neutral within noise** rather than as an improvement: moving from 10× to 100× shifts absolute values by about 3.9, more than the effect we would be claiming. This must be stated explicitly; otherwise one would be passing off a protocol difference as a method gain.

![Figure 3|11.5](figs/fig3_fvd_bars.png)

*Figure 3　Left: 10× FVD; right: 100× FVD. At 10× the likelihood arm is equivalent to no effect, the continued-training control is worse than the base, and only the truth-anchored arm genuinely improves; at 100× the improvement disappears into the noise.*

**Perceptual metrics, which the objective never saw.** Optimizing an acceptance function built on pixel MSE while reporting PSNR invites the objection that the gain is an artifact of optimizing the evaluation metric itself. We therefore score the same 256 generated clips with two metrics that enter neither the acceptance function nor the training loop: SSIM (11×11 Gaussian window, σ=1.5, per frame and then averaged) and LPIPS (AlexNet). Both move in the same direction and by a comparable margin (Table 3b): against tf2k, gtbm2k gains +0.046 SSIM and −0.031 LPIPS alongside +0.881 dB PSNR, better in 248/256 and 233/256 clips respectively (paired t = 16.6 and −14.8, both p < 1e−35). The per-clip changes are strongly co-moving (r = 0.88 between ΔPSNR and ΔSSIM, 0.74 between ΔPSNR and Δ(−LPIPS)), so the selection is not buying one metric at another's expense.

**Table 3b　Fidelity metrics outside the objective (256 test videos, 15 predicted frames)**

| Metric | Base | bm600 | tf2k | gtbm2k | gtbm2k − tf2k | Clips better |
|---|---|---|---|---|---|---|
| PSNR (dB) ↑ | 12.63 | 13.66 | 13.04 | **13.92** | +0.881 | 236/256 |
| SSIM ↑ | 0.5470 | 0.5891 | 0.5522 | **0.5980** | +0.0458 | 248/256 |
| LPIPS ↓ | 0.1838 | 0.1685 | 0.1978 | **0.1667** | −0.0311 | 233/256 |

*Note: neither SSIM nor LPIPS appears in the acceptance function or in any training loss. SSIM is computed per frame with an 11×11 Gaussian window (σ=1.5); LPIPS takes inputs in [−1, 1].*

The likelihood arm tells a subtler story here than on PSNR. bm600 reaches 0.5891 SSIM and 0.1685 LPIPS — within 0.009 and 0.002 of gtbm2k — while its 10× FVD is exactly the base level (79.304 vs 79.310) and its PSNR is 0.26 dB lower. Read together with §4.4, this sharpens rather than weakens the diagnosis: **the likelihood arm buys perceptual sharpness without distributional fidelity**, which is what "prefers typical, sharp samples" predicts. The truth-anchored arm is the only one that improves all three families at once — pixel error, perceptual similarity and distribution — because it is the only one whose acceptance function sits on the same scale as the frames themselves.

### 4.5　Cross-dataset transfer: RoboDesk

To test whether the mechanism depends on the particular distribution of BAIR, we rerun the three arms on RoboDesk in exactly the same way: base, 600 steps of pure continued training, and 600 steps of truth-anchored gtbm. All three share the same official BAIR checkpoint as their starting point; only the training and evaluation data change, with K=2, NF=8, batch size 4 and learning rate 1e-5 untouched. Training takes 92 s for continued training and 4203 s (70 min) for gtbm.

**Table 4　PSNR (dB) on RoboDesk, 256 validation clips, 600 steps**

| Arm | Scoring signal | Mean PSNR | at-5 | at-10 | at-15 | Δ vs base | Δ vs continued |
|---|---|---|---|---|---|---|---|
| Base | — | 14.842 | 15.20 | 14.24 | 13.78 | — | — |
| Continued training, 600 | none (teacher forcing) | 15.789 | 16.16 | 15.34 | 14.89 | +0.947 | — |
| Truth-anchored gtbm | ground-truth pixels | **16.227** | 16.53 | 15.78 | 15.55 | **+1.385** | **+0.438** |

Three readings:

1. **The mechanism transfers.** At the same step budget, gtbm is 0.44 dB above the compute-matched continued-training control and 1.39 dB above the base, with the same sign as on BAIR. This is the external-validity evidence the paper most needs. Repeating both trained arms with two further seeds gives 15.769 ± 0.019 dB for continued training and 16.214 ± 0.012 dB for gtbm, a paired lead of +0.445 ± 0.007 dB, positive in all three seeds (§4.10).
2. **The lead grows with the prediction step.** At step 5 gtbm leads continued training by 0.37 dB; by step 15 the lead is 0.66 dB (15.55 vs 14.89). The gain is not merely making the first few frames look closer; it slows the accumulation of error.
3. **Absolute values are not comparable across datasets.** RoboDesk's base already sits at 14.84 dB, above BAIR's 12.63 dB (simpler scenes, more static backgrounds), so only within-dataset differences can be compared: +1.102 for gtbm over the base on BAIR versus +1.385 on RoboDesk.

On why we do not report FVD for the second dataset: RoboDesk's FVD noise floor is already 60.18 at 256 clips and 91.34 at 128 clips (612.87 for repeating the first frame, 226.74 for the shifted oracle), while the differences among the three arms in Table 4 are far smaller than that noise. We did measure the cost: 32 clips × 10 generations take 441 s, which extrapolates to about one hour of wall-clock per arm for the 10× protocol (256 clips × 10); against a 60.18 floor, a difference of that size cannot be separated from noise. Rather than report an unresolvable number, we report PSNR only on this dataset and state the trade-off here.

![Figure 4|14.6](figs/fig4_robodesk_curve.png)

*Figure 4　PSNR versus prediction step for each arm on RoboDesk. gtbm lies above both continued training and the base throughout, and the gap widens with the prediction step.*

### 4.6　Ablations: K and NF

**Table 5　Ablation on the number of candidates K (all at 600 steps, same start, same hyperparameters)**

| K | Scoring signal | PSNR | 10× FVD | Time per step |
|---|---|---|---|---|
| 1 (no selection, i.e. tf100) | none | 13.050 | 83.966 | 0.19 s |
| 2 (default, gtbm) | ground-truth pixels | 13.733 | 78.337 | 7.7 s |
| 4 (gtbmK4) | ground-truth pixels | 13.782 | 78.298 | 26.1 s |

**Table 6　Ablation on the scoring horizon NF (all at K=2, 600 steps)**

| NF (predicted frames scored) | PSNR | 10× FVD | Time per step |
|---|---|---|---|
| 4 (gtbmNF4) | 13.735 | 79.291 | 5.8 s |
| 8 (default, gtbm) | 13.733 | 78.337 | 7.7 s |

Table 5 gives two readings. First, **the entire gain comes from going from K=1 to K=2** (+0.683 dB, −5.629 FVD); from K=2 to K=4 only +0.049 dB and −0.039 FVD remain, while the step time grows by a factor of 3.4. Second, K=4 is marginally better than K=2 in both PSNR (13.782) and FVD (78.298), but the margin is at or below the run-to-run spread measured in §4.10 (sd 0.044 dB across seeds; paired sd 0.75 FVD), so the correct statement is "K=2 is enough, K=4 is not worth it" rather than "K=4 is better." Stated plainly, K=4 does not beat K=2: the difference lies inside run-to-run variation, K=2 is enough, and doubling K costs 3.4× the step time.

Table 6 shows that PSNR is almost insensitive to NF (13.735 vs 13.733, a difference of 0.002 dB) while FVD is sensitive: NF=4 is 0.954 worse than NF=8. This is consistent with the mechanism: pixel scoring must cover a sufficiently long prediction span to constrain at the distribution level whether a candidate "looks like" the ground truth, whereas a short span can only improve local fidelity in the first few frames. NF=4 is indeed cheaper (5.8 s vs 7.7 s), but the 25% saving in training time costs nearly 1 FVD, which is a bad trade.

Ablations fix K and the step count separately, so we close them with the complementary question: **does the split between K and steps matter when the sampling budget is held fixed?** If the gain is bought by the sampled budget, 600 steps at K=2 (600·log 2 ≈ 416) and 300 steps at K=4 (300·log 4 ≈ 416) should land in the same place. They do: 13.733 versus 13.669 dB, a difference of −0.064 dB, inside the 0.044 dB seed standard deviation measured in §4.10, at 4032 s versus 4136 s of wall-clock (+2.6%). Both sit far above the compute-matched control (+0.70 and +0.63 dB over tf2k). The correct reading is therefore not "K=4 × 300 steps is slightly worse" but that **an equal sampling budget produces an equal result: how the budget is split between K and steps is not a free parameter of the mechanism, and the ceiling is set by the acceptance function rather than by the split.**

**Table 7　Budget-equivalent split: same sampling budget, different K × steps (BAIR, 256 test videos)**

| Arm | Steps × K | Sampling budget (steps · log K) | Wall-clock | PSNR |
|---|---|---|---|---|
| gtbm | 600 × 2 | 416 | 4032 s (44.8×) | 13.733 |
| k4s300 | 300 × 4 | 416 | 4136 s (45.9×) | 13.669 |
| Δ | — | 0 | +2.6% | −0.064 |
| tf2k (control) | 2000 × 1 | — | 1.0× reference | 13.035 |

*Note: wall-clock in this table was metered in the same batch as the split comparison. Elsewhere (Section 3.3, Tables 9 and 11) we quote the nominal 7.7 s per step of the default arm, i.e. 4620 s for 600 steps; the 13% difference between the two figures is batch-to-batch variance on the shared GPU, not a different configuration.*

A last zero-cost check reallocates the training signal instead of the sampling budget. In autoregressive video diffusion, AdaState [32] reports the same structure that §4.5 documents here — error accumulates along the chain, yet under a uniform loss the well-conditioned early frames dominate the mean and absorb optimizer capacity — and weights its per-frame DMD loss by w_i = 1 + α·i/(N−1), with α=2 best within the training horizon and α=4 preferred for long rollouts. The discrete-token analogue is to weight the token cross-entropy of the selected trajectory by the same ramp: candidate generation, scoring and per-step cost are untouched. We ran α=2 and α=4 for 600 steps each at K=2, normalizing by Σw so that the effective learning rate matches gtbm and only the allocation moves. Both arms are worse, monotonically in α: 13.640 dB (α=2) and 13.484 dB (α=4) against 13.733 for uniform weighting, and the deficit grows toward the tail rather than shrinking (at-15: 12.607 and 12.420 against 12.749). Nor is this a frontier trade: every frame from 1 to 15 drops, so the reallocation does not buy late-frame accuracy at the price of the early frames — it simply spends signal. Read with Table 7, the two results state the same fact from opposite ends: within gtbm the ceiling is set by the acceptance function, not by how the loss or the sampling budget is spread over the sequence, and uniform CE is already the best allocation we can find. (The α=4 arm still leads the compute-matched control by +0.449 dB, 189/256, so this is a reallocation penalty rather than a broken mechanism.)

The two checks above vary how the signal is spread over the sequence; a third varies the shape of the objective while keeping the signal identical. We run a published preference-optimization objective, DPO [33], on exactly the pairs gtbm already draws: K=2 candidates, winner defined by pixel MSE to the true future, frozen base checkpoint as reference policy, sequence log-likelihood, β=1, matched steps, batch and learning rate. The arm does train — the implicit margin climbs from 0 to +1.3 and pairwise accuracy from 0.50 to 0.75–1.00, so the model learns to prefer the candidate closer to the truth — but fidelity barely follows: 13.107 dB at 600 steps (+0.071 over the compute-matched control, 142/256, inside noise) and 13.416 dB at 2000 steps (+0.380, 177/256), against 13.733 and 13.916 for gtbm at the same budgets, paired deficits of 0.63 and 0.50 dB (28/256 and 38/256). Raising a likelihood margin is not the same operation as moving probability mass onto the argmin candidate: most of the DPO gradient goes into suppressing the loser, and suppressing a nearly-equally-good sample does not sharpen the winner in pixels. With the two reallocations above, this locates the gain precisely — it is the pointwise cross-entropy placed on the pixel-selected sequence, not the use of ground-truth information in general, not the weighting of the loss, and not the split of the sampling budget.

### 4.7　Inactivity shortcut audit

A pixel-MSE acceptance function carries a structural risk that has nothing to do with likelihood: among K candidates, the one closest to the conditional-mean future tends to be the one with the least motion, so the rule may reward stillness rather than fidelity — the image-side counterpart of the inactivity shortcut recently documented for video reward models [31]. That work reports the bias for a learned physics reward, whose mechanism does not transfer automatically to a pixel criterion, so rather than assume either direction we audit our own acceptance function. On 64 test clips we draw K=4 candidates from gtbm2k and record, per candidate, motion (mean absolute frame difference), texture (mean |∂x| + |∂y|), pixel MSE against the truth, and the L2 distance between I3D features [8] of the candidate and of the ground truth — the same feature space in which FVD is reported.

**Table 8　Audit of the acceptance function for the inactivity shortcut (64 BAIR test clips, K=4 candidates, gtbm2k)**

| Quantity | Value | Reading |
|---|---|---|
| Candidate-pool motion / GT motion | 0.06–0.08 | the generator itself under-moves; no selection rule can repair this layer |
| Selected / pool motion | 0.78 | selection is 22% quieter than the pool, not 2× |
| Pool corr(MSE, motion) | +0.138 | MSE mildly prefers static candidates |
| Relative gate (motion ≥ 0.85 × pool median) | 34% of picks swapped; motion +45.3%; MSE +0.9%; I3D −0.75% | enforcing motion is cheap, and moves the selection closer to the truth in feature space |
| Cross-clip corr(gain over tf2k, GT motion) | −0.198 | the gain is slightly concentrated on static clips |

Three readings follow. First, the bias exists but is **small at the selection layer**: the selected candidate is 22% quieter than the pool average, and pool MSE correlates +0.138 with motion — equivalently, PSNR correlates −0.138 — so low-motion candidates are mildly favoured. Second, the raw statistic P(selected motion < GT motion) = 1.000 must not be read as evidence: every candidate sits at only 6–8% of the ground-truth motion, so the comparison has the ground truth rather than the pool in its denominator, and any argmin over such a pool falls below it by construction. For the same reason an MTR-style absolute rule — reject candidates whose motion falls below a fraction of the ground truth — is infeasible here: at a 0.85 threshold, zero of 64 clips admit a single admissible candidate and the gate degenerates to plain argmin. A pool-relative floor does bind, swapping 34% of selections and raising selected motion by 45.3% at a cost of 0.9% MSE while reducing I3D distance by 0.75%: cheap, and worth roughly −0.04 dB at selection time, below the seed noise. Third, the cross-clip correlation is negative but weak: even if the whole gain on static clips were attributed to metric preference, the mean gain over the control on these clips (+0.93 dB) would remain unexplained.

**The shortcut exists, but it is small at the selection layer; the dominant motion deficit is in generation, which candidate selection cannot repair.** We report the audit as a bound rather than a discovery: it tells a reader how much of the gain could plausibly be metric preference, and the answer is not enough to account for it.

### 4.8　Qualitative comparison

Figure 5 shows predictions from the four models at steps 5, 10 and 15 for the same context and the same sampling seed. At 64×64 resolution the differences should not be overstated: all three models reproduce the scene layout, and the differences appear mainly in the robot-arm contour and tabletop detail of the later frames. At t=15 the arm of the base and of continued training has blurred into a single blob, whereas gtbm still separates the arm from the gripper; on this clip the per-frame PSNR is 13.2 versus 11.6 and 11.9 (clip means 15.77 versus 14.13 and 13.25). This agrees with the statistics over 256 videos: the gain is not a random reshuffling of individual samples but a difference in how fast error accumulates.

![Figure 5|10.8](figs/fig5_qualitative.png)

*Figure 5　Qualitative comparison under the same context and sampling seed. Columns: ground truth, base, continued training, truth-anchored gtbm; rows: prediction step. Numbers below the bottom row are per-frame PSNR (dB).*

### 4.9　Equal-wall-clock control: is the mechanism worth its price?

A 40× costlier step raises an obvious objection: instead of paying 7.7 s per selected step, why not spend the same wall-clock budget on 40× more ordinary steps? The equal-step control in Section 4.3 does not answer this, because it holds steps fixed rather than time. We therefore ran the control directly.

Starting from the same checkpoint, we train with plain teacher forcing for 24 000 steps (4560 s at 0.19 s/step), which matches the 4620 s that gtbm needs for 600 steps to within 1.3%. Everything else is identical.

**Table 9　Equal-wall-clock comparison (BAIR, 256 test videos, PSNR in dB)**

| Arm | Steps | Time per step | Total training time | Mean PSNR |
|---|---|---|---|---|
| tf600 | 600 | 0.19 s | 114 s | 13.050 |
| tf24k (equal-time control) | 24 000 | 0.19 s | 4560 s | 12.956 |
| gtbm | 600 | 7.7 s | 4620 s | **13.733** |

The control lands at 12.956 dB: 0.09 dB below its own 600-step parent, and 0.78 dB below gtbm at the same wall-clock cost. Spending the budget on 40× more unsupervised steps therefore does not merely fail to help — it continues the slow degradation that Section 4.4 documents at 600 and 2000 steps. At equal time, the mechanism is worth +0.78 dB; that is the honest size of the effect once the compute objection is priced in.

Two caveats belong here rather than in a footnote. First, this control was evaluated on PSNR only; we did not measure its FVD, so the +0.78 dB should not be read as a distribution-level claim. Second, +0.78 dB for 40× training compute is a real cost, and it makes gtbm a method for settings where training budget is available and per-frame fidelity is the target — not a free win, and not something to run at inference time.

### 4.10　Seed variance: is the gain larger than run-to-run noise?

Every number above comes from a single training seed, so we retrained each 600-step arm twice more — control and gtbm, on both datasets — changing only the data order and the sampling noise, and re-ran the full protocol: PSNR on BAIR and RoboDesk, and the 10× FVD protocol on BAIR (10 generations per video, 256 videos).

**Table 10　Seed variance at 600 steps (three seeds per arm; PSNR in dB, FVD lower is better)**

| Benchmark (metric) | Arm | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|---|
| BAIR (PSNR) | tf | 13.050 | 13.094 | 13.067 | 13.070 ± 0.022 |
| | gtbm | 13.733 | 13.757 | 13.672 | 13.721 ± 0.044 |
| | paired Δ | +0.683 | +0.663 | +0.605 | **+0.650 ± 0.041** |
| BAIR (10× FVD) | tf | 83.966 | 83.669 | 82.646 | 83.427 ± 0.692 |
| | gtbm | 78.337 | 78.758 | 78.519 | 78.538 ± 0.211 |
| | paired Δ | −5.629 | −4.911 | −4.127 | **−4.889 ± 0.751** |
| RoboDesk (PSNR) | tf | 15.789 | 15.765 | 15.752 | 15.769 ± 0.019 |
| | gtbm | 16.227 | 16.211 | 16.203 | 16.214 ± 0.012 |
| | paired Δ | +0.438 | +0.446 | +0.451 | **+0.445 ± 0.007** |

Three readings.

1. **The PSNR gain is not noise.** Run-to-run standard deviation is 0.02 dB for the control and 0.04 dB for gtbm, an order of magnitude below the effect; the paired difference — same seed index, same data order and sampling noise for both arms — is positive in all three seeds, +0.650 ± 0.041, and even the smallest (+0.605) dwarfs the 0.049 dB spread between K=2 and K=4 that we call below resolution. A paired t-test over the three seed differences gives t = 27.8, p = 0.0013.
2. **The 10× distribution gain is also not noise, and gtbm is the more stable arm.** The control's FVD varies by 0.69 across seeds (82.646 to 83.966) while gtbm varies by only 0.21 (78.337 to 78.758): continuing training without a signal lands in a different distribution each time, whereas truth anchoring lands in roughly the same one. All three paired differences are negative, −4.889 ± 0.751, the weakest being −4.127. A paired t-test over the three seed differences gives t = -11.3, p = 0.0078.
3. **The cross-dataset gain replicates.** On RoboDesk the paired advantage over continued training is +0.445 ± 0.007 dB, positive in every seed with a spread of 0.013 — the transfer claim no longer rests on one run. A paired t-test over the three seeds gives t = 118.

What remains single-seed: the 2000-step arms, the K/NF ablations, and the 100× protocol (for which the subsampled bootstrap is still the only uncertainty estimate). Those are reported as point estimates throughout.

### 4.11　Cost versus benefit: selecting on part of each batch

The equal-wall-clock control answers "this money is worse than simply training longer", but not "can we spend less". This section gives the engineering answer: apply the selection to a fraction of the batches only.

We mix gtbm and plain teacher forcing inside one training loop: each step runs gtbm (K=2, pixel-argmin) with probability p=0.5 and plain teacher forcing otherwise; every other hyperparameter is identical to the 600-step gtbm arm. The measured cost is 3.66 s per step, 2195 s for 600 steps, of which 293 performed a selection — about 19× plain continued training rather than 40×.

**Table 11　Cost versus benefit: 50% batch selection against both endpoints (600 steps, 256 test videos)**

| Arm | Selection rate | Mean PSNR | vs continued | vs base | Train time | Compute price per dB |
|---|---|---|---|---|---|---|
| continued | 0 | 13.050 | — | +0.42 | 114 s (1×) | — |
| hybrid (ours) | 50% | **13.532** | **+0.482** | +0.90 | 2195 s (19×) | **40×** |
| gtbm | 100% | 13.733 | +0.683 | +1.10 | 4620 s (40×) | 59× |

Note: times are wall-clock for 600 steps; "compute price per dB" = the time multiple over continued training divided by the PSNR gain over continued training.

Two readings. First, **half the selection budget buys about seventy percent of the gain**: +0.482 against +0.683, i.e. 71%, while the cost falls from 40× to 19×. Second, **priced per dB the hybrid is cheaper**: 40× against 59×. gtbm therefore does not have to replace the training loop wholesale; it can be blended in.

A cheaper two-stage recipe — run gtbm for a while, then switch back to plain training — is not supported by our data: both the equal-step and the equal-wall-clock controls show that once the selection signal is removed, the distribution stays where continued training left it (tf2k is 4.49 FVD above the base, and 1400 further steps from its 600-step parent recover none of it: 83.966 → 83.805). "Screen and let go" therefore has no evidential basis; keeping the gain requires keeping the selection on, which is exactly what the hybrid does.

### 4.12　External validity: a different architecture

Every experiment above runs on one causal Transformer, so a fair objection is whether the finding is about discrete video models at all or about this checkpoint and this architecture. To answer it we trained a second model on the same tokenizer, the same data and the same 1→15 frame protocol: a **non-autoregressive masked token model**, a bidirectional Transformer (8 layers, width 512, 4.2×10⁷ parameters) trained by masking a random subset of the future tokens and computing cross-entropy only on the masked positions, and decoded with a MaskGIT-style cosine schedule over 10 parallel iterations. It is trained from scratch for 15 000 steps (batch 8), after which we replicate the three arms exactly: 600 steps, batch 4, learning rate 1e-5, K=2, with the scoring signal as the only variable.

**Table 12　Three 600-step arms on the masked token model (256 BAIR test videos)**

| Arm | Scoring signal | Mean PSNR | at-5 | at-10 | at-15 |
|---|---|---|---|---|---|
| masked base | — | 12.983 | 13.18 | 12.26 | 12.22 |
| continued | none | 13.059 | 13.16 | 12.40 | 12.29 |
| likelihood | model's own | 12.160 | 13.91 | 8.95 | 8.97 |
| truth-anchored | ground-truth pixels | **13.096** | 13.92 | 11.44 | 11.31 |

Note: paired differences are per video. gtbm − tf = +0.037 dB (95% bootstrap CI [−0.044, +0.117]; 140 of 256 videos positive); gtbm − bm = +0.936 dB ([+0.896, +0.978]; all 256 videos positive).

Three readings.

1. **The likelihood arm does not merely fail to gain — it collapses.** It ties the truth-anchored arm over the first five frames (13.91 vs 13.92), then falls to about 9 dB from the tenth predicted frame onward while the control stays at 12.4; its mean is 12.160, 0.82 dB below the base (paired over videos, p < 1e-40). The mechanism is plain: selecting on the model's own confidence is a positive feedback loop — the more confident a sample, the more likely it is kept, the more the entropy collapses, until the model settles on high-confidence trajectories that copy the context and do not move; the first frames therefore look excellent and everything that requires motion fails at once.
2. **The truth-anchored arm is the only one that does not collapse.** At 13.096 dB it is 0.11 above the base and 0.04 above continued training, and it stays stable across the horizon (at-15 11.31 vs 8.97 for the likelihood arm).
3. **The direction replicates; the magnitude does not.** The gap between the two scoring signals widens on this architecture to +0.94 dB (all 256 videos positive), consistent with the main experiments; but truth anchoring gains only +0.04 dB over the plain control, with a CI that crosses zero. On this smaller, from-scratch base the diagnosis — likelihood is a low-precision fidelity proxy — holds, while how much truth anchoring buys does not.

We therefore do not report this as "equally effective" but as "the diagnosis transfers, the size of the gain depends on model scale and on how converged the base is". That is a direct answer on external validity and a deliberate narrowing of our own claim.

### 4.13　The diagnosis, tested directly

The argument so far rests on an indirect observation: the likelihood-scored arm stops at the base level. That is consistent with the diagnosis but it does not measure it. We therefore measure it on the candidate pools themselves, with no training. For 64 test clips we draw K=8 trajectories from the base model at the evaluation sampling settings, record each trajectory's exact sum log-likelihood under the model (a separate forward pass, so that the recorded value is the model's own density rather than the temperature-scaled sampling score), and its pixel MSE against the true future over the first NF=8 frames.

**Table 13　What likelihood selection can and cannot recover (base model, 64 test clips, K=8 candidates per clip)**

| Quantity | K=2 | K=4 | K=8 |
|---|---|---|---|
| Agreement, likelihood-best vs pixel-best (chance) | 0.59 (0.50) | 0.41 (0.25) | 0.31 (0.125) |
| PSNR: one sample / likelihood-best / pixel-best | 13.54 / 13.60 / 13.99 | 13.54 / 13.85 / 14.40 | 13.54 / 13.94 / 14.53 |
| Share of the oracle gain recovered | 13% | 36% | 41% |

Four readings.

1. **The two orderings are only weakly related.** The mean within-clip Spearman correlation between log-likelihood and pixel error is −0.20 (median −0.23; Pearson −0.17), and it is negative in 70% of clips: likelihood does carry some information about pixel accuracy, but at a resolution far too coarse to rank eight candidates. Pooled over all 512 candidates the correlation is +0.03, so even this weak relation exists only inside a pool — which is the only place selection uses it.
2. **Selection agreement is above chance but decays with K**: 0.59, 0.41 and 0.31 at K=2, 4 and 8. The candidate the model likes best is usually not the candidate that is closest to the truth.
3. **Likelihood selection therefore recovers only part of the available gain.** On the same pool, taking the pixel-best candidate is worth +0.44, +0.86 and +0.98 dB over a single sample at K=2, 4 and 8, while likelihood-best recovers 13%, 36% and 41% of that. The unrecovered remainder is the ceiling the bm arm cannot pass, and it explains the saturation documented in §4.3 and Table 1 more precisely than "likelihood is anti-correlated with fidelity" would: the signal is not wrong in direction, it is too imprecise, and drawing more candidates does not repair a ranking that is wrong most of the time.
4. **The headroom is of the same order as the gain we report.** The +0.98 dB available from oracle selection over eight candidates on this probe is comparable to the +0.88 dB that training-time correction delivers, but the two numbers are not measured on the same clips, so this is a comparison of magnitude rather than a head-to-head: what costs eight samples per step at inference can be bought once, at training time, and then sampled at unit cost.

![Figure 6|15.5](figs/fig6_diag.png)

*Figure 6　(a) Every candidate of every pool, placed by its within-pool log-likelihood percentile and its pixel error relative to the pool mean; the binned mean falls only from 1.02 to 0.94, i.e. the two orderings are nearly unrelated. (b) What selection recovers: the pixel-best candidate is worth up to +0.98 dB over a single sample, while likelihood-best recovers 13–41% of that at K=2–8.*

This refines rather than overturns §3.4. The structural argument — token likelihood is dominated by the sharpness of thousands of conditional distributions rather than by where the decoded frame lands — predicts a signal that is weakly related to pixel accuracy at best, and that is what the pool shows. The correct statement of the diagnosis is therefore narrower than "misaligned" and stronger for being measured: **likelihood is not a fidelity signal at the precision selection requires; it suppresses drift because it prefers typical samples, and it saturates because typical is not accurate.**

### 4.14　Summary of results

Placing the five groups of numbers side by side yields a clear causal chain: base → pure continued training (only the number of optimization steps changes) → likelihood selection → truth-anchored selection, each step changing exactly one factor. PSNR goes from 12.631 to 13.050 (+0.42, continued) to 13.658 (+0.61, likelihood) to 13.916 (+0.26, truth-anchored), while 10× FVD goes from 79.310 to 83.966 (+4.66) to 79.304 (−4.66) to 78.201 (−1.10). The two metrics diverge already at the small-data fine-tuning step: **PSNR alone would suggest "the more training the better," whereas the distribution metric tells us that the first 600 steps of continued training have already damaged the model and that the selection signal is what pulls it back.**

The second dataset points the same way: on RoboDesk the base goes 14.842 → 15.789 (continued) → 16.227 (gtbm), where continued training contributes +0.947 and the selection signal another +0.438. The step count, hyperparameters and evaluation protocol are identical in both places, and the only variable is the scoring signal, so this causal chain does not depend on a single dataset. Finally, the equal-wall-clock control closes the cost objection: 24 000 teacher-forced steps (4560 s) reach 12.956 dB, 0.78 dB below what gtbm reaches in the same 4620 s.

---

## 5　Discussion

**The selection signal is the lever, not the number of candidates.** With K=2 and the right score we obtain +0.88 dB; with the model's own score the same K buys +0.62 dB and no distributional movement; raising K to 4 adds almost nothing. K cannot repair a score that is too imprecise to rank a pool — that is the one-sentence conclusion of this paper.

**Where this sits relative to RAFT and ReST.** Those methods also fine-tune on self-selected samples, so the honest question is what is new here. Two things. First, the scoring signal: they optimize against a learned or reused reward, we optimize against the benchmark's own per-pixel metric, which removes the reward model and with it the over-optimization surface that prior work documents. Second, and more importantly, the empirical claim: we show that in this model class the model's own likelihood is not a neutral proxy but a low-precision one — it correlates with pixel error at −0.20 and picks the pixel-best candidate 31% of the time at K=8, enough to suppress drift and nowhere near enough to improve fidelity. That claim is testable, we test it, and it is what makes "use pixel error" a derived choice rather than an arbitrary one.

**The 100× protocol: the gain is real at 10× and not resolvable at 100×.** The two protocols give opposite signs. We report both, and the reason is not caution but arithmetic: moving from 10× to 100× shifts absolute FVD by about 3.9, more than the effect being claimed, so at 100× the number cannot distinguish the arms whatever the method does. Fidelity improves significantly, the distribution improves at the 10× protocol, and the 100× distance is unchanged within noise.

**Continued training alone is the largest single confound in this literature.** Continuing a public checkpoint for 600 steps with a small batch and a learning rate of 1e-5 is the default starting point of almost every downstream modification. We show that this step alone is worth +4.66 FVD; in other words, many "improvements" reported without a distribution-level control may simply be repaying the drift they created. gtbm's −0.97 is a net gain that includes offsetting part of this 4.66 drift, and any comparison that omits this baseline is measuring the wrong thing.

**What the agreement across two datasets means.** RoboDesk and BAIR differ in scene content, task type and data scale (31 500 versus 4096 training clips); the only setting held fixed is the scoring scale. The gains over continued training are +0.88 dB (2000 steps) and +0.44 dB (600 steps), and the gains over the base are +1.10 dB (600 steps) and +1.39 dB (600 steps): the magnitude depends on the step budget and on data difficulty, but the direction does not. This supports attributing the gain to "screening candidates by ground-truth pixels instead of model confidence" rather than to the peculiarities of one dataset.

### 5.1　Limitations

Three constraints define where this applies, and one notes what the numbers so far are.

- **64×64 robot video only.** Both datasets (BAIR, RoboDesk) are 64×64 robot manipulation videos with one context frame and 15 predicted frames. Natural-scene video, higher resolution and longer horizons are outside the tested range. RoboDesk is reported with PSNR only: its FVD floor is 60.18 at 256 clips (91.34 at 128), while the arms differ by about 5 on BAIR, so separating that difference there would need far more clips than our budget allows.
- **gtbm needs the true future.** It is a training-time method: there is no deployment path that spends more compute for better samples.
- **The step is about 40× teacher forcing** (7.7 vs 0.19 s/step), 137× at K=4, which sets the scale of model and data this can be applied to.
- **The numbers are single-seed except where stated.** The 600-step arms are replicated over three seeds on both datasets, including the 10× FVD protocol on BAIR (Table 10); the 2000-step arms, the K/NF ablations and the 100× protocol are single-seed point estimates.

---

## 6　Conclusion

We have shown that Best-of-K candidate selection scored by the model's own likelihood cannot improve the fidelity of discrete video world models, whereas the same candidate budget scored by ground-truth pixel error can. Under an equal 2000-step budget, the truth-anchored variant gains +0.88 dB over a control trained for exactly the same number of steps, while that control gains nothing over its 600-step parent (−0.015 dB; its FVD moves 83.966 → 83.805 and stays 4.49 above the base). The lesson: **the scale on which candidates are compared — model confidence or pixel truth — determines whether extra compute turns into quality.** The sign repeats on a second dataset (RoboDesk, +0.44 dB over pure continued training) and on a second architecture (masked token, where the likelihood arm collapses and the truth-anchored arm is the only one that holds), so the diagnosis is not an artifact of one model class; the magnitude is what varies, from +0.88 dB on the 70 000-step iVideoGPT base to +0.04 dB on the smaller masked model. In practice, when compute is tight, applying the selection to half of the batches is the sensible default: 19× cost for seventy percent of the gain (+0.48 dB), at a lower price per dB than full selection (40× versus 59×). Distribution-level transfer is the one claim we hold to PSNR: RoboDesk's 60.18 FVD floor makes the difference between arms unresolvable there, so the distributional evidence rests on BAIR.

---

## References

[1] HA D, SCHMIDHUBER J. World models[J]. arXiv preprint arXiv:1803.10122, 2018.

[2] YAN W, ZHANG Y, ABBEEL P, et al. VideoGPT: video generation using VQ-VAE and transformers[J]. arXiv preprint arXiv:2104.10157, 2021.

[3] WU J, YIN Y, FENG W, et al. iVideoGPT: interactive VideoGPTs are scalable world models[J]. arXiv preprint arXiv:2405.15223, 2024.

[4] VAN DEN OORD A, VINYALS O, KAVUKCUOGLU K. Neural discrete representation learning[C]//Advances in Neural Information Processing Systems (NeurIPS). 2017.

[5] ESSER P, ROMBACH R, OMMER B. Taming transformers for high-resolution image synthesis[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2021: 12873-12883.

[6] ROMBACH R, BLATTMANN A, LORENZ D, et al. High-resolution image synthesis with latent diffusion models[C]//CVPR. 2022: 10684-10695.

[7] UNTERTHINER T, VAN STEENKISTE S, KURACH K, et al. Towards accurate generative models of video: a new metric and challenges[J]. arXiv preprint arXiv:1812.01717, 2018.

[8] CARREIRA J, ZISSERMAN A. Quo vadis, action recognition? A new model and the kinetics dataset[C]//CVPR. 2017: 6299-6308.

[9] MATHIEU M, COUPRIE C, LECUN Y. Deep multi-scale video prediction beyond mean square error[C]//International Conference on Learning Representations (ICLR). 2016.

[10] WANG Z, BOVIK A C, SHEIKH H R, et al. Image quality assessment: from error visibility to structural similarity[J]. IEEE Transactions on Image Processing, 2004, 13(4): 600-612.

[11] ZHANG R, ISOLA P, EFROS A A, et al. The unreasonable effectiveness of deep features as a perceptual metric[C]//CVPR. 2018: 586-595.

[12] HOLTZMAN A, BUYS J, DU L, et al. The curious case of neural text degeneration[C]//ICLR. 2020.

[13] FAN A, LEWIS M, DAUPHIN Y. Hierarchical neural story generation[C]//Annual Meeting of the Association for Computational Linguistics (ACL). 2018: 889-898.

[14] STIENNON N, OUYANG L, WU J, et al. Learning to summarize from human feedback[C]//NeurIPS. 2020.

[15] COBBE K, KOSARAJU V, BAVARIAN M, et al. Training verifiers to solve math word problems[J]. arXiv preprint arXiv:2110.14168, 2021.

[16] WANG X, WEI J, SCHUURMANS D, et al. Self-consistency improves chain of thought reasoning in language models[C]//ICLR. 2023.

[17] DONG H, XIONG W, GOYAL D, et al. RAFT: reward ranked finetuning for generative foundation model alignment[J]. arXiv preprint arXiv:2304.06767, 2023.

[18] GULCEHRE C, PAINE T L, SRINIVASAN S, et al. Reinforced self-training (ReST) for language modeling[J]. arXiv preprint arXiv:2308.08998, 2023.

[19] GAO L, SCHULMAN J, HILTON J. Scaling laws for reward model overoptimization[C]//International Conference on Machine Learning (ICML). 2023.

[20] MICHELI V, ALONSO E, FLEURET F. Transformers are sample-efficient world models[C]//ICLR. 2023.

[21] BRUCE J, DENNIS M, EDWARDS A, et al. Genie: generative interactive environments[C]//ICML. 2024.

[22] HAFNER D, PASUKONIS J, BA J, et al. Mastering diverse domains through world models[J]. arXiv preprint arXiv:2301.04104, 2023.

[23] HO J, SALIMANS T, GRITENKO A, et al. Video diffusion models[C]//NeurIPS. 2022.

[24] BLATTMANN A, ROMBACH R, LING H, et al. Align your latents: high-resolution video synthesis with latent diffusion models[C]//CVPR. 2023: 22563-22575.

[25] EBERT F, FINN C, DASARI S, et al. Self-supervised visual planning with temporal skip connections[C]//Conference on Robot Learning (CoRL). 2017: 344-356.

[26] JANG Y, LEE S, CHO S, et al. RoboDesk: a multi-task robotic manipulation benchmark[J]. arXiv preprint arXiv:2112.03227, 2021.

[27] KARRAS T, AITTALA M, HELLSTEN J, et al. Elucidating the design space of diffusion-based generative models[C]//NeurIPS. 2022.

[28] OPENAI. Video generation models as world simulators[R]. Technical report, 2024.

[29] BABEIZADEH M, FINN C, ERHAN D, et al. Stochastic variational video prediction[C]//ICLR. 2018.

[30] DENTON E, FERGUS R. Stochastic video generation with a learned prior[C]//ICML. 2018.

[31] ZHU H, LYU X, REN P, et al. The inactivity shortcut: improving physics rewards and metrics in inference-time scaling for video generation[J]. arXiv preprint arXiv:2612.04640, 2026.

[32] DALVA Y, YANARDAG P. AdaState: self-evolving anchors for streaming video generation[J]. arXiv preprint arXiv:2605.30349, 2026.

[33] RAFAILOV R, SHARMA A, MITCHELL E, et al. Direct preference optimization: your language model is secretly a reward model[C]//NeurIPS. 2023.
