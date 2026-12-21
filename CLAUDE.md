# Bachelor Thesis: SAR-to-Optical Image Translation Using cGANs

Read this first in every new session. It is the project-state handover; the detailed,
dated record of every decision and result is `codebase/success_criteria.md`.

## Project

- Python codebase plus LaTeX sources for a B.Sc. thesis (AI, Applied Computer Science,
  supervisor Dr. Peter Hofmann) and an MDPI *Remote Sensing* manuscript.
- Author: Ahmed Attia.
- Topic: Sentinel-1 SAR (VV, VH) to Sentinel-2 multispectral translation with pix2pix-type
  cGANs on SEN12MS, and what such translation actually recovers.
- **Paper reframed 2026-12-05** as an evaluation study (realism vs fidelity of SAR-to-optical
  models, evaluation pitfalls), target MDPI *Remote Sensing*. **Current plan (from 2026-12-19):
  `reframed_paper_plan.md`**; `paper_plan.md` is superseded (keep it only for its literature
  list and the old-manuscript keep/drop table). The old "beats other models" / cloud-removal
  paper is abandoned.

## How we work

- **Local machine (Windows):** code is edited and analysed here. The project `.venv`
  (Python 3.13) has numpy, scipy, rasterio and **CPU-only PyTorch** (installed 2026-12-05) for
  smoke tests on synthetic data; real data and GPU runs stay on the remote. The remote runs
  PyTorch 2.4, so use only APIs that exist there.
- **Remote GPU (Linux, RTX A5000, conda env `pytorch-img2img`,
  `~/mdpi_manuscript/code/bachelor-thesis`):** the user runs training and evaluation and
  pushes results; analysis happens locally after `git pull`.
- Checkpoints (`*.pth`, `*.pt`) and arrays (`*.npy`) are gitignored and live on the remote.
- Every analysis script saves its printed output to `codebase/reports/<name>.txt`
  (`report_log.save_output`).
- **Protocol (from 2026-12-19):** new experiments follow `reframed_paper_plan.md` (repo root).
  Changes to it go in its own change log (date, change, reason, whether results were already
  inspected); do not add new amendments to `success_criteria.md`, which is now the closed
  exploratory record (its last entry points to the plan). The original test split is scored
  once (`eval_kid_indices.py` refuses to overwrite a test result unless `FORCE=1`, and any such
  re-run is recorded as diagnostic).
- The user also consults a separate "master agent" as reviewer and often asks for a markdown
  summary to hand over (in chat, not as a file).
- Communication: short, plain language, explain every metric with a concrete example,
  challenge rather than agree, admit mistakes explicitly.

## Branches

- `refine-pipeline`: active branch for all experiments below.
- `master`: main; `paper`: older manuscript work.

## Data (`codebase/dataset_all_seasons_scenesplit/`)

- 32,000 SEN12MS pairs (8,000 per season, first in MD5-hash order of the S1 filename),
  about 18% of SEN12MS. One 256x256 patch per GeoTIFF.
- **Scene-disjoint split** 25,697 / 3,138 / 3,165 patches = 192 / 30 / 30 scenes
  (scene = `roi_group_season_roi_id`). Built by `prepare_data_sen_12_ms.py`.
- The older datasets (`dataset_all_seasons`, etc.) had 100% scene leakage between train and
  test. **Do not use them.**
- Normalisation to [-1, 1]: S1 VV [-25, 0] dB, VH [-32.5, 0] dB; S2 [0, 10000] DN per band.
  Constants in `S1_clip.json` / `S2_clip.json`, mirrored in `myutils.py`.
- `saturation_train_25697.json`: training-split moments and percentiles (p1/p2/p50/p98/p99)
  per band. Source of all fixed display and KID stretch windows. Never derive windows from
  val or test.
- SEN12MS patches overlap their neighbours by up to 50% (geographic footprint).
- **Scene IDs are not geography:** 3 test scenes (`ROIs1158_spring_123`, `ROIs1970_fall_116`,
  `ROIs2017_winter_81`; 361 patches) share ground with training scenes of another season
  (`check_data_integrity.py`). Val is clean. New splits / CV folds must group overlapping scenes.
- Composition: val and test are greener and less bare than train (dense vegetation
  25 / 39 / 35%, bare-urban 32 / 20 / 20%); test contains one snow scene
  (`ROIs1158_spring_26`).
- Extra evaluation sets from unused patches of the training scenes (`prepare_scene_holdout.py`,
  1,500 patches each): `train_sample`, `holdout_overlap`, `holdout_disjoint`. **The two
  holdout sets are season-unbalanced** (94.7% / 84.3% fall, no winter, 103 / 130 scenes);
  descriptive only (correction 1 of the 2026-12-05 third amendment).
- All patches of the 192 training scenes: 143,009 (117,312 unused + 25,697 used), about
  562 GB as float32 X+y.
- **Geographic folds (frozen 2026-12-20, used by all new runs):** `geo_folds/fold_manifest.csv`
  (sha256 `8e03fdd3…f2719`), built by `build_geo_folds.py` from all 180,662 SEN12MS patch
  footprints (59 UTM zones). Patches overlap when the shared area is thicker than 10 m. 10 scene
  pairs overlap (20 of 252 scenes, 9 across seasons, 1 fall-fall; 3.7% of all patches), giving
  242 groups. 5 folds of 6,399-6,401 patches, 1,599-1,601 per season; per outer fold ~23,040
  train + 2,560 inner validation (whole groups, 640 per season). Columns `source_split` /
  `source_row` index the existing `X/y_{train,val,test}.npy`. Test-fold land cover differs
  (S2 proxy bare/urban 19-40%); snow scene `spring_26` in fold 2. IGBP tiles are not on the
  remote. Nearest scenes across folds: 4.4 km; 231 of 252 scenes have none within 50 km.

## Model and training

Script: `codebase/train_pix2pix_lpips_ssim_generate_checkpoints_latest.py`.

- Generator: `Pix2PixWrapper` UNet-256, BatchNorm, **no dropout, no weight decay, no
  augmentation**, resize-conv upsampling, 39,168,269 parameters.
- Discriminator: PatchGAN 70x70 (`define_D("basic")`), spectral norm on all convs,
  InstanceNorm stripped to Identity (built with `norm="instance"` first, see pitfalls),
  2,777,025 parameters for 15 input channels.
- Finals configuration: LSGAN, D targets 0.9/0.0, G target 1.0, `lambda_L1=100`,
  SSIM and LPIPS **off**, mismatch term (wrong-SAR pairs labelled fake), lr_G 1e-4,
  lr_D 5e-5, batch 16, 1,606 iterations per epoch, 50 epochs (about 80,300 iterations),
  constant LR for epochs 1-35 then linear decay to 0 over 36-50, `cudnn.benchmark=True`.
- Env overrides: `ARM`, `SEED`, `EPOCHS`, `LINEAR_DECAY_START`, `GPU_ID`, `NUM_WORKERS`,
  `S2_BANDS` (13 default, or 10 = drop B1/B9/B10 via `bands.py`).
- Arms (`ARM_CONFIG`): `L1-only` (lambda_GAN 0, D trains as observer), `A3` (lambda 1),
  `A3-g3` (lambda 3); earlier arms A_base, A0, A1, A3-g10 exist for the 20-epoch study.
- Output: `trained_arm_<ARM>_s<SEED>[_b10]/pix2pix/` with `history.csv`, plots, samples,
  `probe_scores/`, `checkpoint_last.pt`, epoch snapshots every 5 epochs.
- `run_finals.sh`: runs the finals sequentially, activates the conda env, skips finished runs.
- Per-epoch probe (`arm_probe.py`): 128 fixed val patches (`np.linspace` over val; 29 of 30
  scenes), logs band-pass/high-pass correlation and energy, D margins M (real-fake) and
  C (real-shuffled SAR). For thesis numbers use full-split evaluation, not the probe.

## Evaluation scripts

| script | purpose |
|---|---|
| `eval_kid_indices.py` | full-split metrics per run: L1 (13 and 10 surface bands, per band, per land-cover class), band-pass corr (DoG sigma 2-8) and high-pass corr (sigma 1) on native 10 m bands, KID true/false colour, NDVI/NDWI MAE, bias and spread, per-patch npz. `FINALS=1`, `SPLIT=val/test/<set>`, `COMMON10=1`, `S2_BANDS=10` |
| `baselines.py` | no-skill baselines (per-band training median, global and per season), ground-truth NDVI/NDWI per split, skill |
| `compare_finals_val.py` | registered A3-g3 vs L1-only comparison on a full split (`SPLIT=test`) |
| `compare_finals.py`, `compare_arms.py`, `check_arms.py` | history-based finals summary; 20-epoch arm study criteria |
| `compare_bands.py` | 13- vs 10-band ablation |
| `compare_holdout.py` | scene-holdout diagnostic |
| `scene_diagnostics.py`, `show_scenes.py` | per-scene skill, bright-"water" check, PNG panels into `reports/scenes/` |
| `split_composition.py` | land-cover proxy composition of the splits |
| `test_probe_metrics.py` | sanity test of band-pass/high-pass corr and ratio on known inputs, plus which scales each filter passes (ALL PASS on the remote, 2026-12-05, `reports/test_probe_metrics.txt`) |
| `block_a_metrics.py` | Block A metric functions: SSIM (two data ranges, contrast-structure term), PSNR (two MAX), GMSD, SAM, ring spectra with real coherency and MSC, shift test, index sums, within-season shuffled SAR |
| `test_block_a_metrics.py` | known-answer test of every Block A function and of the scene bootstrap; must print ALL PASS before scoring (passes locally on CPU) |
| `eval_block_a.py` | Block A re-scoring of the nine 13-band finals: per-patch npz per run (`block_a_<split>.npz`, gitignored) plus model-independent `block_a_targets_<split>.npz`; `SPLIT`, `LIMIT` (smoke), `FORCE` |
| `analyse_block_a.py` | numpy only: sanity vs `kid_indices*.json`, metric table with seed / patch / scene intervals, shuffled-SAR reading, spectra, shift test, baselines incl. median-index, strata; `reports/block_a_analysis.txt`, `block_a_summary_<split>.json` |
| `build_geo_folds.py` | all-patch footprints -> overlap groups -> 5 balanced folds + inner validation; writes `geo_folds/` (manifest, groups, overlaps, composition, assertions, summary). Known-answer test `test_build_geo_folds.py` |
| `folds.py` | frozen-manifest access (checksum enforced): `select(fold, role)`, `FoldDataset`, `fold_loaders` (seeded shuffle). Training: `FOLD=k` in the training script (80k-step schedule, pairing fingerprints, `LR_D`, no early abort); test `test_train_cv.py` |
| `build_pixel_sample.py`, `fold_stats.py` | 1,000 fixed pixels per patch (`geo_folds/pixel_sample_*.npy`, gitignored); per-fold training-only percentiles, windows, global / seasonal medians, index medians (`geo_folds/fold_stats_f*.json`). Test `test_fold_data.py` |
| `pixel_mlp.py` | pixelwise SAR baseline (settings fixed, plan 4.1): 30 fits -> `baselines_cv/` (npz weights, `mlp_fits.csv/json`); `load_npz` / `predict` for evaluation. Test `test_pixel_mlp.py` |
| `eval_dev_pilot.py` | lr_D development pilot (fold 0 inner_val only): integrity and pairing checks, trajectory summary, curves, L1 / band-pass / LPIPS / KID / NDVI, paired group-bootstrap differences; `reports/dev_pilot/`. Test `test_eval_dev_pilot.py` |
| `eval_dev_ladder.py`, `show_dev_panels.py`, `check_train_gap.py` | fold-0 development diagnostics on inner_val (and a fixed training sample): baseline-to-GAN comparison with SAM and skill; fixed model-blind panels with raw-GeoTIFF band check; train vs inner-val gap in eval() mode. Tests `test_dev_ladder_panels.py`, `test_check_train_gap.py` |
| `check_data_integrity.py` | raw GeoTIFFs: S1/S2 grid match, footprint overlap across splits in metres, pixel sample (NaN, zeros, out-of-clip) |
| `show_finals.py` | qualitative panels of the finals, same patches for every arm (rule: evenly spaced, or `SCENE=`), fixed training windows: true / false colour, B8 band-pass, 13-band strips; `reports/finals_panels/`. Use this, not the old `infer_generate_optical*.py`, for paper figures |

Skill = 1 - model error / per-season-median-baseline error (0 = no better than guessing).

## Results so far (details and numbers in `success_criteria.md`)

1. **Registered verdict: L1-only preferred over A3-g3.** Band-pass correlation (structures
   repeating every ~90-480 m, peak ~200 m; native 10 m bands) L1-only 0.184 vs A3-g3 0.149 on val (-19%), 0.215 vs 0.162 on test
   (-25%); fails in 3/3 seeds, on val and test, in both band layouts. Guards (L1, NDVI, NDWI
   within 5%) sit at the tolerance edge.
2. **Perception-distortion tradeoff:** A3-g3 has better KID (true colour -14 to -19%, false
   colour -20 to -30%); A3 (lambda 1) is worse on both axes. The GAN has about twice
   L1-only's band-pass **amplitude** (std ratio; roughly 4-5x the energy). For **both** arms
   about 95% of the predicted band-pass variance does not line up with the target
   (correlation ~0.2). The old "correct / wrong structure" decomposition is withdrawn
   (average-then-multiply); Block A replaces it with pooled cross-spectra.
3. **No-skill baseline:** L1 skill +0.22 [+0.10, +0.34] (val) and +0.02 [-0.09, +0.15] (test;
   -0.01 without the 3 scenes that share ground with training) for L1-only: on test, pixel-level
   skill is not distinguishable from zero. NDVI/NDWI skill is clearly positive on both splits
   (vs median-band indices, the stronger baseline here: NDVI +0.43 / +0.22, NDWI +0.39 / +0.27,
   scene intervals above zero; the median-index constant turned out weaker). Snow (`ROIs1158_spring_26`) and haze
   are plausible mechanisms for the weak test skill, not proven causes: without the snow scene
   test skill is still only +0.05, and L1-only is below the baseline on 13 of 30 test scenes.
   **Headline: report the full test set, no scene exclusions.**
4. **Scene-holdout diagnostic, mostly withdrawn:** the holdout sets are season-confounded, so
   "as hard as unseen scenes" and "scene count explains at most a fifth" are withdrawn. What
   holds: seen patches L1 0.043 vs new non-overlapping same-scene patches 0.073 (skill +0.58 vs
   +0.29 at equal baseline error), i.e. the models fit their own training patches far better
   than any new patch. Band-pass correlation 0.27 on training patches is the level these
   models reached, **not** an established input ceiling.
5. **Random-split leakage:** overlap leakage is real in this setup, but its general size is not
   established (the 14-17% / 34-42% figures come from the confounded holdout sets). A clean,
   season-balanced measurement is planned (block D in `paper_plan.md`).
6. **10-band ablation:** dropping B1/B9/B10 has no detectable effect (val and test).
7. **Uncertainty:** seed intervals (n = 3) show training variation only. On saved test
   per-patch L1, resampling scenes gives 9x wider intervals than resampling patches for the
   absolute level; the paired L1 difference survives (A3-g3 worse in 26/30 scenes), the NDVI
   difference does not.
8. **Old manuscript:** its cloud-removal "beats DiffCR" result is invalid. SEN12MS-CR's
   cloud-free targets are SEN12MS patches, and the old winter model trained on them
   (`code_review_report.md:475-483`; correction 14). Never mix old winter results with this
   study.
9. **Block A** (2026-12-05 fifth amendment): pixel and structure metrics (L1, RMSE, PSNR, SSIM,
   SAM, band-pass / high-pass correlation) favour L1-only; LPIPS, KID and NDWI over water favour
   A3-g3; GMSD neither. SSIM at L = 10000 barely changes when the SAR comes from another scene
   (contrast-structure 0.889 vs 0.879). By scale: the GAN aligns as well as L1-only at 350 m and
   above, worse at 30-260 m, and adds unaligned pattern at every scale (passband: 5-6x
   L1-only's); it also places about 1.8-1.9x more correctly aligned pattern (gain beta, scene CI
   excludes 0 on both splits), so the withdrawn decomposition's direction survives.
   It draws most invented pattern where the SAR has least structure and over water. No
   misregistration signal. Qualitatively, L1-only "hedges" (grey, blurred, biased to the mean)
   and the GAN "commits" (sharp, less biased; right on clear water, badly wrong when dark SAR is
   snow, val #3137).
10. **Corrections:** the lambda dose-response within lambda > 0 did not replicate;
   "over-generation" withdrawn; the "192 scenes" data-ceiling explanation superseded; the full
   2026-12-05 audit corrections are the table in the 2026-12-05 (third) amendment of
   `success_criteria.md`.

Metric caveats: SSIM at `data_range` 10000 is **compressed, not inert**: unrelated windows of
std 100 DN still score a contrast-structure term of 0.82 (a perfect match scores 1.0). It is
excluded from the method by choice. PSNR with MAX=10000 inflates narrow bands. KID uses
ImageNet Inception on two triples that cover only **4 bands** (9 of 13 unmeasured), with fixed
training stretch windows; it is permutation-invariant (shuffling outputs between locations
leaves it unchanged) and is reported without a verdict.

## Planned next step (2026-12-20)

- Follow `reframed_paper_plan.md` and its change log. Audit findings behind it:
  `audit_report_2026-12-19.md`.
- Plan in short: 5 geographic folds (overlapping scenes grouped, 32,000-patch pool), L1-only vs
  A3-g3 x 3 seeds (30 runs) + 5 runs A3-g3 with lr_D 2e-4; baselines = global/seasonal median +
  pixelwise VV/VH MLP; frozen SEN12TP zero-shot. Excluded: diffusion, F1/F2, holdouts, new lambdas.
- Step 1 done (folds frozen 2026-12-20, see Data). **We are at step 2: prepare the code**
  (fold data access, fold-specific training statistics, training-script changes, baselines,
  metric definitions, statistics). The literature audit can still run in parallel.
- **The 35 main runs are paused** until the lr_D development pilot is reviewed (plan change log,
  2026-12-20): fold 0, A3-g3, seed 42, lr_D 5e-5 vs 2e-4, under `codebase/trained_dev/`, scored
  on inner_val only by `eval_dev_pilot.py` (-> `reports/dev_pilot/`). Never score fold 0's outer
  test with these runs. A recipe change needs the user's approval and a plan change-log entry.
- New finding to respect: the current LR schedule trains the last epoch at lr = 0; the plan fixes
  it for new runs (80k steps, decay over the last 30%).
- The user wants very short answers and does not want extra pre-registration rules re-proposed.

## Pitfalls already hit

- `get_norm_layer("none")` in the vendored repo switches off conv bias; build D with
  `norm="instance"` and replace `InstanceNorm2d` with `Identity`.
- `apply_spectral_norm` uses the old API (`weight_orig`), not parametrizations.
- Creating a DataLoader iterator draws from the global RNG; the probe slices memmaps directly.
- Runs are not bit-reproducible even with deterministic flags; conclusions use windowed means
  and multiple seeds.
- Every band index is looked up by name via `bands.py`; never hard-code band indices.
- Remote must `git pull` before running; a stale `run_finals.sh` once ran the wrong job list.
- Cross-set comparisons are confounded by set composition; use skill against the
  per-season baseline when comparing sets.
- Taking a subset in one global hash order after a per-season selection hands it to the
  largest season (fall): the holdout sets. Use per-season quotas.
- Averaging two per-patch quantities and then multiplying them is not the average of their
  product; use pooled sums (ratio of sums) or per-patch products, stated in advance.
- Magnitude-squared coherence ignores a consistent shift; the real part of the normalised
  cross-spectrum (= band-pass correlation by scale) does not.
- Shuffled SAR is a chance level only for correlation metrics; KID cannot change under it.
- SEN12MS-CR reuses SEN12MS patches: never score a SEN12MS-trained model on SEN12MS-CR
  without excluding the training footprints.
- Seed intervals are not sampling intervals; patches of one scene are not independent, so
  use the scene bootstrap for anything said about unseen data.
- `report_log` writes into `codebase/reports/` from wherever a script runs: smoke tests on
  synthetic data once overwrote real reports. Set `REPORTS_DIR=<scratch dir>` for smoke tests.

## LaTeX

- `latex_source_code/`: thesis, KOMA-Script `scrbook`, pdfLaTeX, `references.bib`.
- `MDPI_manuscript/` (multi-file, `\input{}` sections) and `MDPI_manuscript_single/`
  (submission), custom `Definitions/mdpi.cls`, `natbib`.
- Compile with `pdflatex` then `bibtex`. Keep figure paths relative to the document root;
  follow MDPI formatting guidelines.
- `MDPI_manuscript/` still holds the old winter / cloud-removal paper. Its numbers are
  scene-leaked and its cloud-removal section is invalid; only background, definitions and
  figure formats are reused (see the keep/drop table in `paper_plan.md`).
