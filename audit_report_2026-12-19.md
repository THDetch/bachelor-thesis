# Audit of repository and experiments, `refine-pipeline` @ `3ee1566`

Date: 2026-12-19. Written for the external reviewer who will recommend next steps.

**Labels used below:** **[V]** = verified here from code, saved outputs or git. **[R]** = taken
from a saved report, not re-run. **[H]** = hypothesis. **[M]** = evidence missing.

**What was done:** read the code, reports and git history and ran read-only analysis on the CSVs
and npz files saved locally. No model or GPU job was run.

**Not accessible locally:** raw GeoTIFFs, `*.npy` arrays, checkpoints and Block A per-patch npz
files. These live on the remote machine.

## 1. Version and scope

- **Commit:** `3ee1566969ab4f4734d9b2ef301a341bee693485`, branch `refine-pipeline`.
- **Current claims** (`CLAUDE.md`, `codebase/success_criteria.md`, `paper_plan.md`). The paper is
  now an evaluation study.
  1. Registered verdict: L1-only is preferred over A3-g3.
  2. There is a realism-vs-fidelity tradeoff.
  3. Test pixel skill is about 0.
  4. Holdout/leakage numbers are mostly withdrawn.
  5. 10-band ablation: no effect.
  6. Block A: metrics split by family (pixel/structure metrics vs perceptual metrics).
- **Manuscript:** `MDPI_manuscript/` still holds the old, invalid winter/cloud-removal paper. No new
  manuscript text exists yet.
- **Protocol:** criteria are written in `success_criteria.md` before scoring, and the test split is
  guarded by `FORCE`. There are 14 amendments; their timing is in §7.
- **Definitions** (`codebase/train_pix2pix_lpips_ssim_generate_checkpoints_latest.py:93-101`):
  - **λ** = `lambda_GAN`, the weight of the LSGAN generator loss. The L1 weight is fixed at 100.
  - **A3** = discriminator (D) with InstanceNorm stripped (bias kept) and spectral norm, plus the
    mismatch term (wrong-SAR pairs labelled fake, weight 0.5), at λ = 1.
  - **A3-g3** = A3 with λ = 3.
  - **L1-only** = A3 with λ = 0. D still trains as an observer but sends no gradient to the
    generator (G).
  - **F1 / F2** are not defined in any current file; they come from CLAUDE.md git history. Both are
    L1-only, seed 42, trained on all patches of the 192 training scenes. F1 uses the finals
    iteration budget (about 80k iterations), F2 uses 50 epochs. Both were dropped from the core plan
    in correction 13 (`success_criteria.md:802`).

## 2. Existing experiments

**Inventory** [V] (all `config.json` files diffed):

| set | runs | seeds | epochs / iterations | notes |
|---|---|---|---|---|
| 20-epoch arm study | A_base, A0, A1, A3, A3-g3, A3-g10, L1-only | 42 only | 20 / 32,120 | old cuDNN deterministic setting; A2 never run |
| 13-band finals | L1-only, A3, A3-g3 | 42, 43, 44 | 50 / 80,300 scheduled | evaluated at epoch 50 |
| 10-band finals | L1-only, A3-g3 | 42, 43, 44 | 50 | ablation |
| older runs | `trained_baseline_scenesplit_sn` (reference), `trained_all_seasons_*` | — | — | the latter uses the leaky old dataset; do not use |

Shared settings for every run:
- Optimiser: Adam with β = (0.5, 0.999); lr_G 1e-4, lr_D 5e-5 (train script `:118-119`); one D step
  per G step.
- D: PatchGAN with ndf 64 and 2,777,025 parameters in every 13-band run.
- G: 39,168,269 parameters; batch 16.
- Checkpoints are on the remote: snapshots every 5 epochs plus `checkpoint_last.pt`. None are
  stored locally.

**Differences besides λ** [V]:
- Within the 13-band finals, the configs differ only in `lambda_GAN`, `arm` and `seed`. D LR,
  D capacity, schedule and data are identical.
- Inherent differences: in L1-only, D sees blurrier fakes, and the epoch-15 abort is disabled (it
  never fired in any run).
- **New finding:** the linear decay reaches lr = 0 one epoch early (train script `:367-376`;
  `history.csv` logs lr 0.0 after epoch 49).
  - Epoch 50 therefore trains at lr = 0. Weights are frozen and only BatchNorm running statistics
    change.
  - Even so, val L1 moved 0.07477 → 0.07515 (A3-g3 s42).
  - So the evaluated model is "49 epochs plus BatchNorm re-estimation". This applies to all arms
    equally and is not a confound, but the text should say so.

**Results, seed means over n = 3, epoch 50** [R] (`reports/block_a_analysis.txt`,
`reports/compare_finals_*.txt`). In the last column, `*` means the scene interval of the
A3-g3 − L1-only difference excludes 0.

| metric | val L1o / A3 / g3 | test L1o / A3 / g3 | g3 − L1o |
|---|---|---|---|
| L1 (13 bands, normalised) | .0726 / .0750 / .0760 | .1027 / .1052 / .1062 | L1o better * |
| L1 skill vs per-season median | +.215 / +.190 / +.179 | +.022 / −.002 / −.012 | — |
| band-pass corr (native 10 m) | .184 / .147 / .149 | .215 / .167 / .162 | L1o better * |
| KID true colour | .124 / .124 / .100 | .157 / .157 / .135 | g3 better (seed CI) |
| KID false colour | .108 / .113 / .075 | .124 / .135 / .099 | seed CI includes 0 |
| SAM (deg) | 9.78 / 10.30 / 10.46 | 11.24 / 11.71 / 11.96 | L1o better * |
| SSIM, L = 10000 | .847 / .818 / .812 | .834 / .799 / .792 | L1o better * |
| SSIM, L = band range | .657 / .580 / .565 | .643 / .557 / .538 | L1o better * |
| PSNR, MAX 10000 (dB) | 32.1 / 31.5 / 31.2 | 31.0 / 30.4 / 30.1 | L1o better * |
| LPIPS (AlexNet, RGB) | .628 / .605 / .583 | .656 / .615 / .592 | g3 better * |
| DISTS, FID | not computed [V] | | |

**Is the tradeoff monotonic? No.**
- **λ = 1 (A3)** pays the full structure cost (band-pass corr −20 to −22%, L1 +3%) and buys **no KID
  gain** (true colour −0.3%, false colour +4.8 to +9.4%). Only λ = 3 improves KID.
- **A3 vs A3-g3** is within seed noise on band-pass correlation; on val the order even flips.
- **Monotonic in λ:** LPIPS (improves), and L1, SAM and SSIM (worsen). Three points with n = 3 seeds
  cannot establish a curve. The 20-epoch r = −0.93 dose-response did not replicate (correction 1).
- **MAE vs skill vs correlation:** within one split, skill is a fixed monotone transform of MAE,
  because the baseline is the same for every arm. So skill adds nothing to the ranking; it only
  changes the level, and it does that differently per split. Correlation is a separate axis and can
  rank the arms differently (it does for A3 vs A3-g3 on val).

## 3. Splits and holdouts

**Composition**, reproduced from the pair CSVs [V]:

| set | patches | scenes (sp / su / fa / wi) | season % (sp / su / fa / wi) | patches per scene, median [min–max] | estimated full scene size, median |
|---|---|---|---|---|---|
| train | 25,697 | 192 (43 / 49 / 65 / 35) | 24.9 / 25.0 / 25.0 / 25.1 | 135 [69–228] | 760 |
| val | 3,138 | 30 (7 / 8 / 10 / 5) | 26.4 / 24.9 / 25.3 / 23.4 | 104 [24–165] | 633 |
| test | 3,165 | 30 (6 / 8 / 10 / 6) | 24.2 / 24.9 / 24.9 / 26.0 | 105 [32–163] | 623 |
| train_sample | 1,500 | 192 | 25.4 / 23.4 / 25.6 / 25.6 | 8 | 760 |
| holdout_overlap | 1,500 | 103 (0 / 38 / 65 / 0) | 0 / 5.3 / **94.7** / 0 | 18 | 759 |
| holdout_disjoint | 1,500 | 130 (16 / 49 / 65 / 0) | 1.3 / 14.3 / **84.3** / 0 | 10 | 760 |

**Hash-selection bug: verified exactly.**
- Per-season hash cut-offs are spring .1958, summer .1736, fall .1277, winter .2488.
- `prepare_scene_holdout.py:133` sorts all candidates in one global hash order. The sets were then
  filled from hashes .1277 to .1981.
  - Below .1736 only fall patches remain unused.
  - Summer patches enter from .1736 and spring patches from .1958.
  - The winter cut-off (.2488) is never reached, so there are no winter patches.

**Scene-size bias: verified, with a mechanism.**
- `prepare_data_sen_12_ms.py:380-392` assigns scenes largest first, to whichever split is furthest
  below its quota. Train's deficit stays largest until it is about 70% full.
- Result: in every season the largest 30–56 scenes all go to train. The first val/test scene
  appears at size rank 38/56 (spring), 43/65 (summer), 57/85 (fall) and 31/46 (winter).
- An exact cross-check: SEN12MS has 180,662 patches in 252 scenes (paper, see Sources), and the
  training scenes hold 143,009. So training scenes average 745 patches and val/test scenes
  average 628.
- The maximum patch ID per scene is similar across splits (837 / 835 / 833), but the estimated grid
  fill is 0.89 for train vs 0.75 for val/test. **So val/test scenes are not smaller in area; more of
  their patches are missing.**
- Scene size and fill do **not** predict per-scene skill: Spearman −0.20 / −0.15 on test and
  −0.12 / −0.07 on val, all p > 0.29.

**Geographic overlap across splits** [R], from `reports/check_data_integrity.txt`, which reprojects
GeoTIFF bounds and works across seasons:
- 3 test scenes overlap 3 training scenes of another season: 168 overlapping patch pairs, maximum
  overlap 0.93.
- 7 train–train scene pairs overlap. Val overlaps nothing.
- Limitation [V]: only the 32,000 selected patches were checked. That is right for leakage of what
  was actually trained on, but not enough for any rebuild that uses all patches.

**Overlap vs disjoint holdout: differences beyond overlap** [V]:
1. Season mix (94.7% vs 84.3% fall; spring only in disjoint).
2. Hash range (disjoint extends to .198).
3. Disjoint covers 27 extra scenes, and has fewer patches per scene.
4. **"Disjoint" is checked only against training patches of the same scene**
   (`prepare_scene_holdout.py:146-147`). Overlap with geographically overlapping training scenes of
   other seasons is not checked; for example, 21 disjoint patches lie in `ROIs1970_fall_64`, which
   overlaps a test scene.
5. [H] Disjoint patches are probably enriched at scene edges and grid gaps, because they need all of
   their up to 8 neighbours to be unselected. Not checkable without the patch bounds [M].
6. Ground-truth NDVI/NDWI distributions match closely (mean NDVI 0.253 in both).

**New season-matched reading** [V, post-hoc, about 10 scenes per season]:
- Per-season L1-only skill:
  - val: spring −0.004, summer +0.457, fall +0.081, winter +0.215.
  - test: spring +0.072, summer +0.092, fall −0.070, winter −0.107.
- The fall-dominated holdouts score +0.37 (overlap) and +0.29 (disjoint).
- Against season-matched unseen fall scenes, the familiar-scene advantage looks **larger** than the
  season-mixed comparison suggested. This reverses the direction of the withdrawn "disjoint is as
  hard as unseen scenes" reading. It is still a hypothesis.

**What a season- and scene-matched rebuild needs:**
- Per-season quotas, with overlap and disjoint patches drawn **within the same scenes** (k of each
  per scene, over all 192 scenes) and matched on land cover.
- The overlap test run against **all** training patches across scenes, using bounds from the raw
  GeoTIFFs on the remote.
- Comparison against val/test using per-season skill.
- Cost: only data preparation plus inference of the existing nine finals (minutes of GPU).

## 4. Metrics and baselines

**Definitions** [V]:
- **L1:** mean absolute error in [−1, 1] units, pooled over pixels and bands. 0.0726 ≈ 363 DN.
- **Skill:** 1 − ΣL1_model / ΣL1_baseline, pooled (ratio of sums, so patch-weighted). The baseline is
  the per-band training median per season (every 4th training patch, 1,000 pixels each). Note that
  the model never receives the season label but the baseline does.
- **Band-pass correlation:** per patch and per band, the Pearson correlation of the
  DoG(σ2) − DoG(σ8) residuals on B2/B3/B4/B8. These are averaged over bands, then over patches. It
  keeps at least half the amplitude at repeat distances of 92–476 m.
- **Band-pass "ratio":** the mean over patches of std(pred)/std(target)
  (`eval_kid_indices.py:207`). It is an amplitude ratio.
- **NDVI/NDWI:** computed in DN after inverting the clip, with a 100 DN floor on the denominator.
  MAE and bias are pooled over pixels.
- **KID** (`eval_kid_indices.py:68`, `:167`):
  - torchmetrics Inception (2048-dimensional pool features), subsets of 1,000 × 100.
  - Inputs: training p2–p98 stretch to uint8, then bilinear resize to 299 with antialiasing.
  - Two band triples, B4/B3/B2 and B8/B4/B3, so only 4 bands are measured.
  - The reference set is the targets of the same split. The ± it reports is the spread across
    subsets, not a sampling interval.
- **Index baselines:** NDVI/NDWI of the per-season median bands, and the per-season median index.
  The median-index baseline turned out weaker on val/test.

**Aligned vs unaligned decomposition** (pooled per FFT ring, rings at 92–476 m):
- Definitions: β = ΣRe P_fr / ΣP_rr is the gain of the prediction regressed on the target. Aligned
  power = β², unaligned power = ΣP_ff/ΣP_rr − β², and R = ΣRe P_fr / √(ΣP_ff ΣP_rr). Re P_fr is the
  real part of the cross-spectrum between prediction and target.
- Check: L1-only unaligned = 0.0954 − 0.0737² = 0.0900 ✓.
- **Amplitude vs energy, resolved:**
  - The mean per-patch std ratio of A3-g3 over L1-only is **2.0×** (amplitude, DoG estimator).
  - The pooled passband **power** ratio is **5.8× (val) and 5.3× (test)**, i.e. 2.3–2.4× in
    amplitude.
  - The "4–5× energy" in CLAUDE.md understates the pooled estimator.
  - The share of predicted passband power that is unaligned is 94% for L1-only and 96–97% for
    A3-g3, so "about 95%" holds.

**Do the SSIM/PSNR settings support the claimed metric problems?**
- **SSIM at L = 10000 is compressed:** two unrelated windows with std 100 DN give a
  contrast-structure term of 90000/110000 = 0.82 ✓. The contrast-structure term barely moves under
  shuffled SAR (test 0.889 vs 0.879) ✓.
- **SSIM overall at L = 10000** drops 0.834 → 0.785 under shuffling. Calling it "insensitive" is an
  artefact of the 10%-of-level rule (`INSENSITIVE`, `analyse_block_a.py:332`).
- **PSNR:** MAX only shifts the level by a constant per band. Differences are identical (−0.88 dB
  under either MAX), and the shuffle drop is identical (2.5 dB). The "PSNR at MAX = 10000 is
  insensitive to location" label on test is **purely a rule artefact**: a 10% tolerance on a dB
  value whose offset depends on MAX.

**Pixelwise SAR-conditioned baselines: none exist** [V]. Only constant baselines exist. Block C
(per-pixel network) has not been run.

## 5. Uncertainty and reusable outputs

**Per-scene CSV:**
- Location: `c:\Users\aattia012\Claude\mdpi_manuscript\audit_scratch\audit_per_scene.csv`, outside
  the repo; 60 scenes × 37 columns.
- Columns:
  - season, patch count, estimated full scene size and the geographic-overlap flag;
  - baseline L1 (13 bands);
  - seed-mean L1, band-pass corr and NDVI MAE for all 3 arms;
  - L1 skill per scene;
  - **per-seed** test L1 over the 10 shared bands and NDVI MAE.
- Gaps [M]: val per-seed per-scene values exist only on the remote, in the Block A npz. The baseline
  per scene is 13-band only.
- A compact version is in the appendix.

**What the current intervals capture:**
- **Seed t-intervals (n = 3)** capture training variation only.
- **Scene bootstrap** (`analyse_block_a.py:588`) is unstratified. It runs on **seed means** (so no
  seed variation), on ratio-of-sums statistics, and is paired across arms. For skill it does
  resample model and baseline sums together and recompute skill in each replicate ✓.
- **Nothing captures seed and scene variation together.**

**What a paired, season-stratified comparison needs:**
- Resample scenes within each season (5–10 scenes per cell) and recompute model and baseline sums
  and skill inside each replicate.
- Add seed variation, either by also resampling seeds or with a two-level bootstrap.
- Use the Block A per-patch npz files, which hold per seed and per patch values. CPU only.

**Scene-weighted vs patch-weighted skill** [V]:

| L1-only skill | pooled (patch-weighted) | ratio of scene means | median per-scene skill | scenes below the baseline |
|---|---|---|---|---|
| val | +0.215 | +0.201 | +0.130 | 7/30 |
| test | +0.022 | +0.031 | +0.073 | 13/30 |

- Pooled skill weights each scene by n × baseline error.
- The snow scene supplies **31%** of the test denominator. The top 3 scenes supply 90% of test's
  skill numerator and 46% of val's.
- Mean per-scene skill is unusable: test `winter_69` has baseline error 0.032 and skill −2.32.

## 6. Validation of earlier interpretations

| claim | status | evidence |
|---|---|---|
| ~2% test vs 22% val skill | **Numbers supported; contrast overstated** | Pooled values reproduced. Scene CIs overlap (val [+.10, +.34], test [−.09, +.15]). Each split's figure hinges on single scenes: without water scene `summer_76`, val falls to +0.15; without snow scene `spring_26`, test rises to +0.05. Medians are 0.13 vs 0.07. Large season heterogeneity (§3). |
| Information ceiling from training-patch correlation (0.27) | **Unsupported** (already reworded, correction 6) | 0.27 is in-sample, from a model that fits training L1 to 0.043. Loss, optimisation and the S1–S2 time gap are confounded. A ceiling needs a much stronger estimator or a Bayes bound. |
| Snow / haze / temporal mismatch as causes | Snow: **partially supported**. Haze: **unresolved**. Temporal: **unresolved, plausible** | Snow: one scene, baseline L1 0.78, ~⅓ of pooled error, but the snow mechanism is not observed [M]. Haze: visual only. SEN12MS S2 is a **cloud-free TOA mosaic, possibly of several dates**, with S1 timing unstated and only the season window as a bound (verified, Sources). No dates per patch [M]. |
| Weak discriminator from its LR or margin | **Unresolved; inference from LR unsupported** | lr_D is half of lr_G (TTUR inverted) but D_out_fake is healthy at 0.32. The A3-g3 real/fake margin M is 0.05–0.07 while the shuffled-SAR margin C is 0.21–0.25. The observer D on L1-only reaches M = 0.63, so the architecture can separate outputs. A small M fits a weak D **or** a G near equilibrium; the logs cannot tell them apart. |
| "14% is a lower bound" on leakage | **Unsupported** | Comes from season-confounded sets. Season-matched, the inflation is 17–26% (0.0624 vs fall 0.0755 / 0.0842) [H, about 10 scenes]. The bias runs in both directions. |
| KID gains establish multispectral or conditional realism | **Unsupported** | 4 of 13 bands; ImageNet features; unconditional (unchanged by permuting outputs); false-colour seed CI includes 0; non-monotonic in λ. |
| Scene-size differences caused by cloud filtering | **Overstated / mis-attributed** | The difference *between splits* comes from the greedy assignment [V]. Size variation *within SEN12MS* comes from manual patch removal (no-data, clouds, jet streams; ~36k patches) and scene-level discards (Sources), not from clouds alone. |

**Theory:**
- **L1 → conditional median, MSE → conditional mean.** Supported only per output, per pixel, given
  enough capacity and data. A sum of L1 terms gives **component-wise** medians, so indices built from
  them are not median indices (the NDVI example in correction 8). For A3-g3 the GAN term shifts the
  target. L1-only is trained on the evaluation metric, so winning on L1 is partly by construction.
- **Conditional-sampler argument (R vs R²).** It needs:
  - (i) an exact conditional-mean regressor;
  - (ii) an exact sampler whose residual is independent given the SAR;
  - (iii) correlation pooled over one population.

  None holds here:
  - The generator is **deterministic**: no z input and no dropout, so it is not a sampler.
  - Band-pass correlation is a mean of per-patch correlations, not a pooled one.
  - An ideal sampler has the same β as the conditional mean. Observed β for A3-g3 is 1.9× L1-only's.
  - The observed GAN R of 0.19 is far above L1-only's R² of 0.057.

  A useful by-product: for an exact conditional mean, power ratio = β = R² in pooled form. L1-only
  shows 0.095 / 0.074 / 0.057, roughly mean-like but shrunk. A3-g3 shows 0.55 / 0.139 / 0.035, far
  from both ideals.
- **VV, VH, VV−VH.** Supported for ordinary least squares with an intercept. In dB, VV−VH is an exact
  affine combination, and it stays affine after the [−1, 1] normalisation, so the design matrix is
  singular. Two caveats: separate clipping (VV < −25 dB affects 0.75% of training pixels) breaks the
  exact dependence slightly, and a linear-power ratio would not be dependent. Models currently use
  only VV and VH.

## 7. Evaluation history

**Checkpoint selection:** always the last epoch (20 for arms, 50 for finals). No best-val selection
anywhere ✓. Deviation: the registered primary estimator was the probe window 48–50, but the
full-split epoch-50 value is reported (correction 10).

**Decisions driven by val:**
- The arm design.
- Withdrawing U (after A3).
- Redefining C and adding M (after g3/g10).
- Retiring T (after L1-only).
- The λ grid, and choosing A3-g3 plus L1-only for the finals. A3 was added to the finals only
  implicitly ("all nine").
- The finals verdict, made on the same split used for selection.

**Decisions driven by test:**
- The `FORCE` diagnostic re-run.
- The scene diagnostics.
- The 10-band ablation (motivated by test skill collapsing).
- The headline wording.
- The Block A design and its post-hoc choice of baseline.
- The reframing of the whole paper into an evaluation study.

**Amendment timing (git):** amendments precede their results by commit order: the comparison rule
at 11-14 14:13 before L1-only results at 15:59; the KID spec at 19:44 before results at 20:09; the
diagnostic amendment at 11-29 20:37 before results at 21:41; Block A at 12-05 17:37 before results
at 18:27. **Exception:** the holdout amendment ("registered before scoring") first appears in the
same commit (`97c7470`) as `compare_holdout.txt`.

**Untouched evaluation:** none within SEN12MS. All 252 scenes are in use, and val/test have been
inspected scene by scene. Only an external cohort remains fresh.

## 8. Next steps

### Minimum necessary fixes (no training)

**1. Uncertainty re-analysis.** Season-stratified, paired, two-level (scene × seed) bootstrap with
skill recomputed per replicate. Report pooled, scene-ratio and median skill, per-season skill, and
leave-one-scene-out influence.
- *Question:* is the val–test skill difference, and the verdict, robust to scene and seed sampling
  together?
- *Why current runs can't answer it:* not a gap in the runs. The current intervals simply omit one of
  the two sources each.
- *Cost:* CPU minutes on the remote.
- *Criterion (register first):* report a skill difference between splits only if its stratified
  interval excludes 0.

**2. Text corrections.**
- Epoch 50 = 49 effective epochs plus BatchNorm re-estimation.
- Amplitude vs power wording (2.0× amplitude; 5.3–5.8× pooled power).
- The PSNR/SSIM "insensitive" labels. Replace the 10% rule with a scale-free one, e.g.
  (model − shuffled) / (model − chance) or the drop compared with the arm difference.
- The holdout amendment as unverifiable pre-registration.
- "Disjoint" being checked within scenes only.
- Season heterogeneity of skill.
- KID stated as 4-band and unconditional.

**3. A SAR-conditioned pixelwise baseline without deep training.** Per season, a 2D-binned
(VV, VH) → per-band training-median lookup, optionally plus local mean/std features. Score it with
the same code.
- *Question:* how much of the U-Net's skill needs spatial context?
- *Why current runs can't answer it:* only constant baselines exist.
- *Cost:* CPU, under an hour.
- *Criterion:* if the U-Net's skill over this baseline has a scene interval including 0 on test,
  report that test skill comes from per-pixel backscatter only.

**4. Only if any leakage claim stays:** rebuild the holdouts as described in §3 and score the
existing nine runs. Cost: data preparation plus minutes of GPU. Otherwise drop the leakage numbers.

### Optional experiments (at most two)

**A. Zero-shot external confirmation on SEN12TP with the existing 9 finals.**
- *Question:* does the registered primary result (A3-g3 lower band-pass correlation than L1-only)
  replicate on untouched data?
- *Why current runs can't answer it:* every SEN12MS split has been touched.
- *Requirements:*
  - Inference only.
  - The S1 preprocessing must match: σ⁰ dB GRD, same clips.
  - Exclude any SEN12TP footprints that overlap SEN12MS.
  - Note that SEN12TP is L2A while training used TOA mosaics. Absolute L1 and skill will be biased;
    per-patch correlation is nearly invariant to an affine change per band.
- *Cost:* data download and preparation, plus about 0.1 unit of GPU.
- *Criterion:* pre-register the paired band-pass-correlation difference with a scene bootstrap. It
  replicates if the interval is below 0. L1 and KID are descriptive only.
- This addresses the largest weakness, external validity, more cheaply than Block G's retraining.

**B. Discriminator-strength test, in two steps.**
- *Step (i), no G training:* train a fresh PatchGAN or classifier, real vs fake, on frozen outputs of
  each finals run from the training split, and measure held-out AUC on val. *Cost:* under 0.2 unit
  per run.
- *Step (ii), only if (i) shows high separability (AUC ≫ the training-D margins):* A3-g3 with
  lr_D = 2e-4, 3 seeds (≈ 3 units). This one-factor version is cleaner than Block B's four-factor
  recipe change.
- *Question:* is "the GAN costs structure" specific to a handicapped D?
- *Why current runs can't answer it:* the margins can't separate a weak D from equilibrium.
- *Criterion:* if the band-pass-correlation gap's scene CI includes 0 while KID improves, word the
  claim as recipe-dependent; otherwise it holds across D strength.

**Which lever addresses the largest remaining weakness?**
- The largest weakness is external validity: one dataset, 60 heterogeneous scenes, a reused test
  set.
  - An external cohort addresses it.
  - Another SEN12MS geographic split (Block D, about 70 units) mostly re-measures scene variance on
    data already seen.
  - D LR/capacity answers a reviewer critique of the GAN arm, not robustness of the headline.
  - Another model family (Block E) widens scope but adds pilot-tuning freedom at 10–15 units.
- **Keep F1/F2 paused.** They don't touch the realism–fidelity question and cost about 562 GB of
  data. More patches of the same 192 scenes don't add scene diversity, and the season-matched
  reading [H] suggests the bottleneck is unseen scenes, not same-scene data.

## Sources (verified by reading the source unless marked)

- **SEN12MS:** Schmitt, Hughes, Qiu, Zhu 2019, "SEN12MS – A curated dataset of georeferenced
  multi-spectral Sentinel-1/2 imagery for deep learning and data fusion",
  https://arxiv.org/abs/1906.07789.
  - 180,662 triplets in 252 scenes (56 / 65 / 85 / 46).
  - S1 is GRD IW σ⁰ in dB, with no mosaicking.
  - S2 is a cloud-free mosaic per ROI and season. Its TOA input comes from the companion paper,
    https://doi.org/10.5194/isprs-annals-IV-2-W7-145-2019, where `mosaic()`/`qualityMosaic()` can
    combine several dates.
  - 256 px patches at stride 128 (50% overlap).
  - 600 scenes reduced to 252 by inspection, and 216,596 patches reduced to 180,662 by manual removal
    (no-data, clouds, jet streams).
  - No maximum S1–S2 time gap is stated.
- **OSCAR:** Lee, Kim, Shin, Kim, Nam 2026, "OSCAR: Optical-aware Semantic Control for Aleatoric
  Refinement in Sar-to-Optical Translation", https://arxiv.org/abs/2601.06835. Uses an SD2.1
  ControlNet, RGB only, and a **random 80:20 SEN12MS split**. Metrics are perceptual-heavy and no
  seeds are reported. Relevant to the literature audit (Block F) as an example of the evaluation
  practice the paper critiques, not as a direct comparator.
- **BBDM:** Li, Xue, Liu, Lai, CVPR 2023, "BBDM: Image-to-Image Translation with Brownian Bridge
  Diffusion Models", https://arxiv.org/abs/2205.07680. SAR-to-optical uses:
  - cBBDM, https://arxiv.org/abs/2408.07947 (VHR MSAW data; split unverified);
  - CABDM (IGARSS 2025, SEN12MS) and LCCBBDM (ICASSP 2026) — metadata only, **unverified**.
  - BBDM is a candidate for Block E.
- **Perception–distortion:** Blau & Michaeli 2018, https://arxiv.org/abs/1711.06077 ✓.
- **SEN12MS-CR:** Ebel et al. 2021, https://arxiv.org/abs/2009.07683. Built on SEN12MS cloud-free
  patches; official test split of 7,893 patches ✓.
- **SEN12TP:** https://doi.org/10.5281/zenodo.7342060. At most 12 h between S1 and S2; S2 is L2A;
  2,319 scenes ✓.

## Appendix: per-scene table

L1 (13 bands) and band-pass corr are seed means; skill is L1-only vs the per-season median.

```
split,scene,season,n,base_L1,L1o_L1,A3_L1,g3_L1,L1o_bp,A3_bp,g3_bp,L1o_skill
val,ROIs1970_fall_81,fall,85,0.0558,0.0741,0.0814,0.0808,0.0617,0.0484,0.0513,-0.33
val,ROIs1970_fall_37,fall,87,0.0381,0.0522,0.0543,0.0541,0.3295,0.2711,0.2829,-0.37
val,ROIs1158_spring_6,spring,137,0.0538,0.0601,0.0633,0.0659,0.2290,0.1897,0.1954,-0.12
val,ROIs1868_summer_8,summer,111,0.0533,0.0585,0.0605,0.0626,0.2838,0.1898,0.1926,-0.10
val,ROIs1970_fall_41,fall,80,0.1468,0.1535,0.1462,0.1310,0.1040,0.0894,0.1192,-0.05
val,ROIs1158_spring_97,spring,141,0.0394,0.0425,0.0470,0.0491,0.1948,0.0869,0.0753,-0.08
val,ROIs1158_spring_41,spring,133,0.0422,0.0426,0.0426,0.0422,0.2776,0.1764,0.1901,-0.01
val,ROIs1158_spring_40,spring,104,0.0682,0.0678,0.0714,0.0790,0.0445,0.0872,0.0559,+0.01
val,ROIs1970_fall_85,fall,76,0.0554,0.0540,0.0579,0.0595,0.3059,0.2764,0.2671,+0.03
val,ROIs1158_spring_109,spring,65,0.0647,0.0621,0.0654,0.0670,0.2620,0.2126,0.2029,+0.04
val,ROIs1158_spring_121,spring,121,0.0733,0.0717,0.0746,0.0775,0.2382,0.2046,0.1873,+0.02
val,ROIs1868_summer_93,summer,24,0.0987,0.0861,0.0944,0.0898,0.0654,0.1333,0.1625,+0.13
val,ROIs1970_fall_131,fall,46,0.0597,0.0510,0.0573,0.0601,0.3676,0.2685,0.2636,+0.14
val,ROIs1158_spring_83,spring,128,0.0741,0.0681,0.0682,0.0697,0.3476,0.2983,0.2986,+0.08
val,ROIs1868_summer_19,summer,93,0.1281,0.1188,0.1183,0.1191,0.1095,0.0811,0.0799,+0.07
val,ROIs1970_fall_118,fall,70,0.1057,0.0917,0.0947,0.0961,0.2321,0.1746,0.1696,+0.13
val,ROIs1970_fall_42,fall,82,0.0758,0.0568,0.0624,0.0655,0.2185,0.1727,0.1716,+0.25
val,ROIs2017_winter_77,winter,125,0.1273,0.1136,0.1138,0.1193,-0.0336,-0.0046,-0.0145,+0.11
val,ROIs1970_fall_102,fall,89,0.0966,0.0768,0.0801,0.0793,0.2417,0.1609,0.1735,+0.21
val,ROIs1868_summer_140,summer,121,0.0707,0.0541,0.0583,0.0587,0.2916,0.2225,0.2166,+0.23
val,ROIs1970_fall_26,fall,90,0.1120,0.0885,0.0977,0.0980,0.1062,0.1141,0.0952,+0.21
val,ROIs1970_fall_84,fall,89,0.1536,0.1280,0.1245,0.1229,0.3151,0.3384,0.3605,+0.17
val,ROIs2017_winter_140,winter,165,0.0993,0.0846,0.0885,0.0876,0.1612,0.1368,0.1527,+0.15
val,ROIs1868_summer_90,summer,101,0.1091,0.0823,0.0834,0.0844,0.3785,0.3317,0.3256,+0.25
val,ROIs2017_winter_21,winter,152,0.0746,0.0536,0.0566,0.0586,0.1642,0.0815,0.0916,+0.28
val,ROIs2017_winter_84,winter,149,0.1045,0.0779,0.0774,0.0779,0.0238,0.0543,0.0698,+0.25
val,ROIs1868_summer_11,summer,103,0.0776,0.0237,0.0288,0.0297,0.0727,0.0481,0.0738,+0.69
val,ROIs2017_winter_61,winter,142,0.1842,0.1342,0.1368,0.1408,0.0882,0.0619,0.0487,+0.27
val,ROIs1868_summer_146,summer,113,0.1292,0.0543,0.0555,0.0563,0.0914,0.0475,0.0540,+0.58
val,ROIs1868_summer_76,summer,116,0.1881,0.0231,0.0231,0.0236,0.1234,0.1045,0.0993,+0.88
test,ROIs2017_winter_69,winter,163,0.0316,0.1048,0.1035,0.1014,-0.0376,0.0013,0.0162,-2.32
test,ROIs1158_spring_26,spring,132,0.7822,0.8174,0.8205,0.8213,-0.0200,-0.0539,-0.0673,-0.04
test,ROIs1970_fall_57,fall,85,0.0700,0.1160,0.1169,0.1142,0.2745,0.2922,0.2964,-0.66
test,ROIs1970_fall_19,fall,76,0.0371,0.0852,0.0899,0.0894,0.1166,0.0393,0.0472,-1.30
test,ROIs1970_fall_35,fall,89,0.0434,0.0604,0.0668,0.0672,0.1207,0.0814,0.0962,-0.39
test,ROIs1868_summer_29,summer,109,0.0596,0.0697,0.0721,0.0759,0.1338,0.1325,0.1290,-0.17
test,ROIs1868_summer_143,summer,112,0.0621,0.0710,0.0730,0.0766,0.2236,0.1454,0.1232,-0.14
test,ROIs1868_summer_102,summer,91,0.0620,0.0701,0.0721,0.0740,0.2703,0.2181,0.2071,-0.13
test,ROIs1868_summer_47,summer,120,0.0460,0.0510,0.0528,0.0544,0.1865,0.1149,0.1288,-0.11
test,ROIs1970_fall_116,fall,73,0.0630,0.0675,0.0706,0.0732,0.2330,0.1557,0.1560,-0.07
test,ROIs2017_winter_109,winter,137,0.0625,0.0648,0.0663,0.0670,0.2240,0.1773,0.1632,-0.04
test,ROIs1970_fall_33,fall,83,0.0775,0.0787,0.0817,0.0829,0.2256,0.1672,0.1723,-0.02
test,ROIs1970_fall_91,fall,88,0.0573,0.0583,0.0634,0.0657,0.2507,0.1876,0.1828,-0.02
test,ROIs2017_winter_126,winter,92,0.0793,0.0760,0.0765,0.0761,0.2691,0.1553,0.1510,+0.04
test,ROIs1970_fall_147,fall,90,0.0582,0.0545,0.0578,0.0594,0.2251,0.1556,0.1494,+0.06
test,ROIs2017_winter_104,winter,127,0.0677,0.0621,0.0652,0.0660,0.3238,0.2531,0.2525,+0.08
test,ROIs1868_summer_104,summer,32,0.0803,0.0560,0.0598,0.0629,0.1880,0.1247,0.1115,+0.30
test,ROIs1970_fall_129,fall,41,0.1017,0.0817,0.0855,0.0882,0.3344,0.2775,0.2451,+0.20
test,ROIs1158_spring_148,spring,140,0.0862,0.0783,0.0837,0.0857,0.4144,0.3408,0.3185,+0.09
test,ROIs1970_fall_132,fall,87,0.1095,0.0945,0.0952,0.0978,0.2080,0.1562,0.1438,+0.14
test,ROIs1868_summer_17,summer,119,0.0843,0.0722,0.0744,0.0745,0.4059,0.3009,0.2957,+0.14
test,ROIs1158_spring_21,spring,121,0.0981,0.0815,0.0835,0.0810,0.1134,0.0945,0.1238,+0.17
test,ROIs2017_winter_81,winter,150,0.0801,0.0662,0.0699,0.0724,0.1637,0.1324,0.1148,+0.17
test,ROIs1158_spring_9,spring,107,0.0646,0.0439,0.0448,0.0471,0.0857,0.0851,0.0903,+0.32
test,ROIs1868_summer_56,summer,103,0.0796,0.0563,0.0598,0.0612,0.4644,0.3465,0.3394,+0.29
test,ROIs2017_winter_62,winter,153,0.0906,0.0698,0.0728,0.0729,0.2187,0.1480,0.1240,+0.23
test,ROIs1970_fall_134,fall,77,0.1048,0.0627,0.0659,0.0664,0.2553,0.2061,0.2070,+0.40
test,ROIs1158_spring_145,spring,128,0.1145,0.0832,0.0837,0.0858,0.3517,0.3065,0.2870,+0.27
test,ROIs1868_summer_120,summer,102,0.1130,0.0732,0.0739,0.0725,0.1419,0.1599,0.1658,+0.35
test,ROIs1158_spring_123,spring,138,0.1112,0.0595,0.0625,0.0649,0.2333,0.1873,0.1831,+0.47
```
