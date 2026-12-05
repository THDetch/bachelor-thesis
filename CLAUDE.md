# Bachelor Thesis: SAR-to-Optical Image Translation Using cGANs

Read this first in every new session. It is the project-state handover; the detailed,
dated record of every decision and result is `codebase/success_criteria.md`.

## Project

- Python codebase plus LaTeX sources for a B.Sc. thesis (AI, Applied Computer Science,
  supervisor Dr. Peter Hofmann) and an MDPI *Remote Sensing* manuscript.
- Author: Ahmed Attia.
- Topic: Sentinel-1 SAR (VV, VH) to Sentinel-2 multispectral translation with pix2pix-type
  cGANs on SEN12MS, and what such translation actually recovers.

## How we work

- **Local machine (Windows):** code is edited and analysed here. **PyTorch is not installed
  locally**; only `python -m py_compile` and numpy-only scripts run here.
- **Remote GPU (Linux, RTX A5000, conda env `pytorch-img2img`,
  `~/mdpi_manuscript/code/bachelor-thesis`):** the user runs training and evaluation and
  pushes results; analysis happens locally after `git pull`.
- Checkpoints (`*.pth`, `*.pt`) and arrays (`*.npy`) are gitignored and live on the remote.
- Every analysis script saves its printed output to `codebase/reports/<name>.txt`
  (`report_log.save_output`).
- **Pre-register before scoring:** criteria, estimators and the reading of an experiment go
  into `success_criteria.md` as a dated amendment before results exist; post-hoc changes are
  labelled as such. The test split is scored once (`eval_kid_indices.py` refuses to overwrite
  a test result unless `FORCE=1`, and any such re-run is recorded as diagnostic).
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
- Composition: val and test are greener and less bare than train (dense vegetation
  25 / 39 / 35%, bare-urban 32 / 20 / 20%); test contains one snow scene
  (`ROIs1158_spring_26`).
- Extra evaluation sets from unused patches of the training scenes (`prepare_scene_holdout.py`,
  1,500 patches each): `train_sample`, `holdout_overlap`, `holdout_disjoint`.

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

Skill = 1 - model error / per-season-median-baseline error (0 = no better than guessing).

## Results so far (details and numbers in `success_criteria.md`)

1. **Registered verdict: L1-only preferred over A3-g3.** Band-pass correlation (structures
   repeating every ~90-480 m, peak ~200 m; native 10 m bands) L1-only 0.184 vs A3-g3 0.149 on val (-19%), 0.215 vs 0.162 on test
   (-25%); fails in 3/3 seeds, on val and test, in both band layouts. Guards (L1, NDVI, NDWI
   within 5%) sit at the tolerance edge.
2. **Perception-distortion tradeoff:** A3-g3 has better KID (true colour -14 to -19%, false
   colour -20 to -30%); A3 (lambda 1) is worse on both axes. The GAN adds about twice the
   band-pass energy of L1-only, most of it not aligned with the target.
3. **No-skill baseline:** L1 skill +0.22 (val) and +0.02 (test) for L1-only; NDVI/NDWI skill
   clearly positive (+0.20 to +0.42); water best. Test is dominated by a snow scene (C-band
   cannot see dry snow) and hazy targets (L1C is top-of-atmosphere). **Headline: report the
   full test set, no scene exclusions.**
4. **Scene-holdout diagnostic:** new non-overlapping patches of training scenes are about as
   hard as unseen scenes (L1 position 0.95-1.01 between seen patches and val). The gap
   reflects **patch-level content novelty**, not necessarily over-capacity. Band-pass
   correlation is only 0.27 even on training patches, suggesting an input/registration
   ceiling for mid-scale structure.
5. **Random-split leakage:** patches overlapping training patches score 14-17% lower L1 and
   34-42% higher band-pass correlation than a scene split. Keep this for the thesis.
6. **10-band ablation:** dropping B1/B9/B10 has no detectable effect (val and test).
7. **Corrections already made:** the lambda dose-response within lambda > 0 did not
   replicate; absolute band-pass energy ratios are estimator-dependent ("over-generation"
   withdrawn); the earlier "192 scenes" data-ceiling explanation was superseded.

Metric caveats: SSIM is inert at the usual `data_range` for reflectance (86-100% of windows
below sqrt(C2)) and is excluded from the method; PSNR with MAX=10000 inflates narrow bands;
KID uses ImageNet Inception on 3 bands with fixed training stretch windows and is reported
without a verdict.

## Planned next step (user instruction, 2026-12-05)

1. Report the **full test set** as headline; add a descriptive per-scene breakdown of
   level/patch-mean error vs structure error, without thresholds.
2. Reword the holdout finding as in result 4 above.
3. Two extra runs, **L1-only, seed 42, trained on all patches of the 192 training scenes**
   (val and test unchanged):
   - **F1:** same iteration budget as the finals (about 80k iterations).
   - **F2:** 50 epochs.
   - Both: constant LR, linear decay over the last 30% of training, memmap loading,
     original normalisation constants and probe patches. Report the season distribution of
     the new training set.
   - Before building the training set: exclude all `holdout_disjoint` and `holdout_overlap`
     patches, and every pool patch whose footprint intersects any `holdout_disjoint` patch
     (buffer). Assert zero footprint intersection between `holdout_disjoint` and the
     training set; report how many patches the buffer removed and the final size.
   - Score on `holdout_disjoint` (same set as the finals), val, test; `holdout_overlap`
     descriptively only.
   - No flips, dropout or weight decay for now.
   - Practical check: about 117k unused training-scene patches; float32 X+y is about 3.9 MB
     per patch, so the full set needs on the order of 500 GB of disk. Confirm space first.
   - LR schedule is currently epoch-based (`LINEAR_DECAY_START`); an iteration budget and
     "last 30%" need a small change to the training script.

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

## LaTeX

- `latex_source_code/`: thesis, KOMA-Script `scrbook`, pdfLaTeX, `references.bib`.
- `MDPI_manuscript/` (multi-file, `\input{}` sections) and `MDPI_manuscript_single/`
  (submission), custom `Definitions/mdpi.cls`, `natbib`.
- Compile with `pdflatex` then `bibtex`. Keep figure paths relative to the document root;
  follow MDPI formatting guidelines.
