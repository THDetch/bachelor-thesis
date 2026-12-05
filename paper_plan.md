# Paper plan: evaluation study, MDPI *Remote Sensing*

Agreed 2026-12-05 after two external reviews. Every block is registered in
`codebase/success_criteria.md` before it runs. "Unit" = compute of one 50-epoch finals run;
about 20 units have been run so far.

**Working title:** *Realism versus Fidelity in SAR-to-Optical Translation: A Controlled
Evaluation of Regression, Adversarial and Diffusion Models on Unseen Scenes* (fixed after the
freeze; if E is dropped: *Realistic but Not Right? What Adversarial Training Buys and Costs in
Sentinel-1 to Sentinel-2 Translation*).

## Blocks

| Block | What | Why | Units | Status |
|---|---|---|---|---|
| **A. Re-analysis** | Existing nine finals, val and test: per-patch re-scoring, scene-level intervals, scale-resolved spectra (real coherency), shuffled-SAR and shift controls, median-index baseline, raw-data integrity, full metric table | Fixes every analysis problem the audit found and builds the evaluation code all later blocks reuse. No training. | 0 | **done** (results: fifth amendment); gain-beta interval pending |
| A2. 13-band feature distance | KID-style distance on SSL4EO-S12 features (all 13 bands), validated by one-band perturbations | KID covers 4 of 13 bands; reviewers will ask for an Earth-observation feature space. | 0 | to register |
| **B. Reference recipe** | Official pix2pix defaults (vanilla GAN, BatchNorm, dropout, lr 2e-4) and its L1-only twin, 3 seeds each | Answers "your GAN was badly configured" with the standard recipe instead of our tuned one. | 6 | to discuss |
| **C. Baselines** | Per-pixel network (1x1 convs, sees one SAR pixel) and an MSE-trained U-Net, 3 seeds each | Shows how much skill needs spatial context, and gives the right comparison (conditional mean) for diffusion averages. | ~4 | to discuss |
| **D. Cross-validation** | 5 folds of the 32,000 patches, built as whole scenes, random patches, or random patches with overlapping neighbours removed; size-matched; L1-only and A3-g3 | Clean, season-balanced leakage measurement split into overlap and scene familiarity, and the main comparison on all 252 scenes. Folds must keep geographically overlapping scenes together (Block A found 3 test-train and 7 train-train pairs). | ~70 | to discuss |
| **E. Diffusion** | One standard conditional diffusion model, same data and metrics; pilot on val (max 3 configurations), then 3 seeds | The most likely reviewer request ("why only pix2pix?"); single samples vs their average test the realism-fidelity trade-off directly. | ~10-15 | to discuss |
| **F. Literature audit** | Fixed search of Sentinel-1 to Sentinel-2 translation papers; record metrics, split type ("unstated" vs "demonstrably leaky"), baselines, seeds, bands | Turns "SSIM is common" into evidence about evaluation practice; motivates the paper. | 0 | to discuss |
| **G. External cohort** | SEN12TP (S1/S2 at most 12 h apart, L2A), 10 surface bands, split by location, L1-only and A3-g3, 3 seeds, test scored once | The SEN12MS test has informed development; this is the only fresh confirmation. A cohort comparison, not a causal test of timing or haze. | ~6 + data | to discuss |
| Secondary | lambda 0.3 and 10 (3 seeds); scene-count learning curve kept for reviewers | Nice for the trade-off figure; not needed for the claims. | 6 | after core |

**Out of this paper:** F1/F2 (all patches of the training scenes), cloud removal, new
architectures or SOTA claims, augmentation, downstream classification.

## Finish line

1. Register a block before running it; any change after results is labelled post-hoc.
2. When every registered run is scored once, the experiment list is **frozen**. New ideas go
   to future work or the reviewer reserve.
3. Sections 1-3 can be written now; Sections 4-5 after the freeze.
4. Trim order if it gets too long: secondary items, then the GAN under the leaky CV policies.
   Never the scene-fold seeds or G.

## Layout

1. Introduction: realism-oriented metrics and leaky splits; 4-5 contributions.
2. Related work: SAR-to-optical models; evaluation practice (audit table); perception-distortion; spatial leakage.
3. Data and methods: SEN12MS (and SEN12TP), scene split and composition; models and baselines; training protocol and pre-registration; metrics, skill and uncertainty; cross-validation design.
4. Results: realism vs fidelity (one KID-vs-structure figure); where structure differs (scale, SAR texture, land cover, season); what is recovered (baselines, bands, indices, failure modes); how evaluation choices change conclusions (metric, split, uncertainty).
5. Discussion: why the GAN adds structure that does not line up; evaluation checklist; limitations; future work.
6. Conclusions. Appendix: discriminator study and health margins, metric validation, 10-band ablation, per-scene tables, amendment log. Code, split lists, per-patch scores and weights on Zenodo.

## From the old manuscript

| Keep and adapt | Drop |
|---|---|
| Intro motivation, related work on GAN/diffusion SAR-to-optical (cloud-removal methods cut to one paragraph) | Every number of the old winter model (scene-leaked) |
| Problem formulation, SEN12MS description, clipping and normalisation | Cloud-removal section, SOTA table, "high fidelity" wording |
| Architecture text (update to current G and D); SSIM/PSNR/SAM/LPIPS definitions with settings caveats | Old training setup; SSIM/LPIPS-loss and 60 m ablations; per-band SSIM figure |
| Metric survey table, rebuilt as the audit (fix: SAM row lists 10 papers but says 11; two of the 16 "studies" are reviews) | "No augmentation because the data is diverse" |
| Figure formats; the "structureless SAR gives noise" observation, turned into the SAR-structure strata | |

## Literature (for the review section)

Checked: **C** = existence confirmed in this session (Crossref, DataCite, arXiv, Zenodo,
OpenAlex or GitHub); **A** = from the literature search, abstract seen, not re-checked;
**K** = standard reference, DOI not re-checked. Verify every DOI before citing.

*Closest work*
- C Sarkar et al. 2026, "SAR-TopoGuard: training-free, speckle-aware topological verification for structure-preserving SAR-to-optical translation", IEEE GRSL 23, 10.1109/LGRS.2026.3753492. Inference-time filter against hallucinated detail; 3 seeds, scene-disjoint SEN1-2; no GAN-off arm.
- C Wagner 2026, "Evaluating SAR-to-optical image translation using pix2pix with different loss functions", diploma thesis, TU Wien, 10.34726/hss.2026.123201. L1 weight drove PSNR/SSIM, GAN terms drove realism; SEN1-2. Read before claiming novelty.
- K Isola et al. 2017, "Image-to-image translation with conditional adversarial networks", CVPR, 10.1109/CVPR.2017.632. Same U-Net with L1 vs L1+cGAN on natural images.
- A Fuentes Reyes et al. 2019, "SAR-to-optical image translation based on conditional generative adversarial networks: optimization, opportunities and limits", Remote Sensing 11:2067, 10.3390/rs11172067.
- A Roßberg & Schmitt 2023, "A globally applicable method for NDVI estimation from Sentinel-1 SAR backscatter using a deep neural network and the SEN12TP dataset", PFG, 10.1007/s41064-023-00238-y.
- A Zhao et al. 2022, "A comparative analysis of GAN-based methods for SAR-to-optical image translation", IEEE GRSL, 10.1109/LGRS.2022.3177001.
- A Bai, Pu, Xu 2023, "Conditional diffusion for SAR to optical image translation", IEEE GRSL, 10.1109/LGRS.2023.3337143.
- A Zhang et al. 2021, edge information and polarization in cGAN SAR-to-optical, Remote Sensing 13:128, 10.3390/rs13010128.
- A Guo et al. 2021, edge-preserving cGAN (EPCGAN), Remote Sensing 13:3575, 10.3390/rs13183575. May contain a GAN-off ablation; check.
- C Patel 2026, "Translate or teach? Translating Sentinel-1 SAR for a frozen CLIP model loses information", Zenodo preprint, 10.5281/zenodo.24693327.

*Reviews*
- A Xiong et al. 2023, cGAN SAR-to-optical and cloud removal survey, Remote Sensing 15:1137, 10.3390/rs15041137.
- C Dove et al. 2026, "Recent advancements in deep learning for SAR-to-optical image translation: a systematic literature review (2021-2025)", IEEE JSTARS, 10.1109/JSTARS.2026.3682953.
- A Wang et al. 2026, deep generative models for SAR-to-optical translation survey, Information Fusion, 10.1016/j.inffus.2026.104905 (content unverified).

*Datasets and splits*
- K Schmitt et al. 2019, "SEN12MS", ISPRS Annals, arXiv:1906.07789. Seasonal S2 mosaics (winter 1 Dec 2016 - 28 Feb 2017, etc.), L1C.
- A Schmitt, Hughes, Zhu 2018, "The SEN1-2 dataset", ISPRS Annals, 10.5194/isprs-annals-IV-1-141-2018.
- C Ebel et al. 2021, "Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery" (SEN12MS-CR), IEEE TGRS, 10.1109/TGRS.2020.3024744. p. 5: built on SEN12MS patches; 50% overlap; official test split 7,893 patches.
- C Schmitt & Wu 2021, "Remote sensing image classification with the SEN12MS dataset", ISPRS Annals, 10.5194/isprs-annals-V-2-2021-101-2021; official hold-out scene list in github.com/schmitt-muc/SEN12MS (`splits/`, about 10% of patches).
- C Roßberg & Schmitt 2023, SEN12TP dataset, Zenodo, 10.5281/zenodo.7342060.
- A Rußwurm et al. 2020, "Meta-learning for few-shot land cover classification", CVPRW EarthVision, 10.1109/CVPRW50498.2020.00108. Removed the 50% overlap for independence.

*Spatial leakage*
- K Kattenborn et al. 2022, "Spatially autocorrelated training and validation samples inflate performance assessment of convolutional neural networks", ISPRS Open J. Photogramm. Remote Sens., 10.1016/j.ophoto.2022.100018. Up to 28% inflation.
- K Ploton et al. 2020, "Spatial validation reveals poor predictive performance of large-scale ecological mapping models", Nat. Commun., 10.1038/s41467-020-18321-y.
- A Karasiak et al. 2022, spatial dependence between training and test sets, Machine Learning 111:2715-2740, 10.1007/s10994-021-05972-1.
- A Meyer & Pebesma 2021, area of applicability, Methods Ecol. Evol., 10.1111/2041-210X.13650; 2022, Nat. Commun., 10.1038/s41467-022-29838-9.
- A Wadoux et al. 2021, "Spatial cross-validation is not the right way to evaluate map accuracy", Ecol. Model., 10.1016/j.ecolmodel.2021.109692. Counterpoint: justify the split by the use case.
- K Kapoor & Narayanan 2023, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns, 10.1016/j.patter.2023.100804.

*Perception-distortion*
- K Blau & Michaeli 2018, "The perception-distortion tradeoff", CVPR, 10.1109/CVPR.2018.00652 (arXiv:1711.06077).
- K Ledig et al. 2017, SRGAN, CVPR, 10.1109/CVPR.2017.19.
- A Hester et al. 2026, flow matching for Sentinel-2 super-resolution, arXiv:2605.00367.
- A Wolters, Bastani, Kembhavi 2023, "Zooming out on zooming in", arXiv:2311.18082. Counterpoint: GANs win on human-aligned scores.
- A Aybar et al. 2024, benchmark for optical remote-sensing super-resolution, IEEE GRSL, 10.1109/LGRS.2024.3401394.

*Metrics*
- K Wang et al. 2004, SSIM, IEEE TIP, 10.1109/TIP.2003.819861. K Xue et al. 2014, GMSD, IEEE TIP 23:684-695.
- K Bińkowski et al. 2018, "Demystifying MMD GANs" (KID), ICLR, arXiv:1801.01401. K Zhang et al. 2018, LPIPS, CVPR.
- A Kynkäänniemi et al. 2023, "The role of ImageNet classes in Fréchet Inception Distance", ICLR, arXiv:2203.06026.
- A Jayasumana et al. 2024, "Rethinking FID", CVPR, 10.1109/CVPR52733.2024.00889.
- C Starz, Hoeser, Huth 2026, "Assessing the quality of synthetic earth observation data: metric suitability and comparison with expert rankings", Int. J. Remote Sens., 10.1080/01431161.2026.2763749.
- C Underwood et al. 2026, "Rethinking perceptual similarity for remote sensing" (RSPD; includes SAR-to-optical), arXiv:2611.21816.
- A Nilsson & Akenine-Möller 2020, "Understanding SSIM", arXiv:2006.13846.
- K Wang et al. 2023, "SSL4EO-S12", IEEE GRSM, arXiv:2211.07044 (13-band L1C weights for A2).

*Venue (from the search, not re-checked):* Remote Sensing IF 4.3, about 22 days to first
decision, fee about CHF 2,700; thesis-based papers fine with the student as first author and
the thesis cited.
