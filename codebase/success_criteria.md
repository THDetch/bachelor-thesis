# Success criteria

Pre-registered before any arm was launched. `check_arms.py` applies these mechanically.

Shared config for every arm: seed 42, full current train split (25,697 patches),
lambda_L1 = 100, lambda_GAN = 1, LSGAN with D targets 0.9/0.0 and G target 1.0,
lr_G 1e-4, lr_D 5e-5, no scheduler, no warm-up, single G forward, 20 epochs,
checkpoint every 5 epochs, new run directory per arm, auto-resume off.

## Arms

| arm | discriminator | extra term | isolates vs |
|---|---|---|---|
| A_base | InstanceNorm + SN | none | reference |
| A0 | InstanceNorm + SN | mismatch | A_base -> conditioning |
| A1 | norm stripped, bias kept, SN | none | A_base -> normalization |
| A2 | D as A1 | instance noise | A1 -> noise |
| A3 | D as A1 | mismatch | A1 -> conditioning; A0 -> normalization |
| A3-g3 | D as A1 | mismatch, lambda_GAN 3 | A3 -> adversarial weight |
| A3-g10 | D as A1 | mismatch, lambda_GAN 10 | A3 -> adversarial weight |
| L1-only | D as A1 | mismatch, lambda_GAN 0 | A3 -> is the GAN doing anything? |

Every arm's D has bias on all 5 convs and spectral norm on all 5, and all five arms have
an identical parameter count of 2,777,025 - `InstanceNorm2d` is built with `affine=False`,
so replacing it with `Identity` removes nothing learnable. The startup assertions check
this, so each contrast above differs by exactly the one thing named.

## Criteria

| id | criterion | threshold | A_base (reference run) |
|---|---|---|---|
| S1 | D not saturated | mean `D_out_fake` >= 0.10 **and** mean `D_loss` >= 0.02, over epochs 11-20 | 0.0329 / 0.0162 |
| S2 | G_GAN not pinned | mean `G_GAN` <= 0.90, over epochs 11-20 | 0.9621 |
| S3 | no drift into collapse | mean `D_out_fake`(18-20) / mean `D_out_fake`(9-11) >= 0.50 | 0.302 |
| T | texture | mean `probe_hf_ratio`(18-20) >= A_base + 0.05 | 0.4347 (bar: 0.4847) |
| F | fidelity | mean full-val `val_L1`(18-20) <= 1.10 x A_base, same window | 0.07755 (limit: 0.08531) |
| ~~C~~ | redefined, see the 2026-11-14 amendment | raw shuffle margin | - |
| M | added 2026-11-14, see that amendment | raw real/fake margin | - |
| ~~U~~ | withdrawn, see the 2026-11-08 amendment | reported, not scored | - |

S1 and S2 use the training-time epoch averages in `history.csv`.
T and C use the 128 fixed validation patches, identical indices in every arm.
F uses the full validation split, unchanged from the reference run.

### Amendment, 2026-10-24

Decided after A_base finished and **before any treatment arm was launched**.

A_base reproduced the reference run's epochs 11-20 mean `D_out_fake` to within 0.07%
and hit `D_out_fake` < 0.05 in the same epoch, but individual epochs differ by up to
24%. The run is not bit-deterministic: `cudnn.deterministic=True` constrains cuDNN
convolutions only, not the other non-deterministic CUDA reductions in the graph.

Four criteria originally read a single epoch, which at that noise level is not a
stable estimator - S3 scored 0.367 on the reference run and 0.249 on A_base for the
same configuration, half the distance to its own threshold. The thresholds and
definitions are unchanged; only the estimator is now a windowed mean:

- S3: mean(18-20) / mean(9-11)
- T: mean(18-20), and the absolute 0.25 clause is dropped - A_base sits at 0.43,
  so every arm would have cleared it and the clause carried no information
- F: mean(18-20)
- C: per-patch scores pooled across epochs 18-20, then bootstrapped

C is evaluated against an absolute threshold, so it needs no A_base reference. A_base
itself ran before per-patch scores were persisted, so its C figure above is the mean of
the three per-epoch point estimates rather than a pooled bootstrap. It is 0.0218
against a 0.10 bar, so the estimator makes no difference to the verdict.

In A0 and A3 the S1 D-loss figure is `0.5 * (L_real + L_fake)` only; `L_mismatch` is
logged separately so the number stays comparable across arms. `D_out_fake` is always
the `(real_A, fake_B)` pair.

### Amendment, 2026-10-25: criterion U

Added **after A1 finished**, and applied retrospectively to every arm.

A1 passed S1, S2 and S3 while being the weakest arm in the set. S1-S3 were written to
detect a *saturated* D; they cannot detect the opposite failure, a D too constrained to
learn. A1's D improved only +4.0% at recognising real images over 20 epochs - a task
that does not depend on G at all - against +30.8% for A_base and +92.5% for A0, and its
outputs stayed inside a 0.04 band for the whole run. Meanwhile its generator's
high-frequency energy grew 132% while the correlation of that energy with the target
stayed flat at 0.02: more texture, none of it in the right place.

U tests that D is supplying a usable signal rather than merely an unsaturated one:

- `probe_hf_corr` - correlation between the prediction's and target's high-frequency
  residuals, land bands, sigma = 1. Distinguishes recovered structure from noise, which
  T's ratio cannot.
- `train_gan_l1_grad_ratio_param` - the GAN/L1 gradient ratio measured over G's
  parameters rather than at `fake_B`. What the optimiser actually steps on.

Both are referenced to A_base, since an absolute threshold for either would be
arbitrary. `probe_hf_corr` did not exist when A_base, A0 and A1 ran; `backfill_probe.py`
recomputes it from the epoch snapshots those runs saved. The back-filled figure is a
single epoch, not the 18-20 window, and `check_arms.py` labels it as such.

### Note for later: TTUR

An SN discriminator without normalization usually wants a higher `lr_D`. The current
5e-5 was chosen to handicap a D that was winning outright, which is the opposite of A1's
problem. If A3's D is also weak - watch `D_out_real` from epoch 1 to 20 - rerun A1 and
A3 with `lr_D = 2e-4` as A1b/A3b before concluding anything about normalization.

### Amendment, 2026-11-08: lambda_GAN grid, selection rule, criterion U withdrawn

A3 took 6 of 7 criteria and failed only U, on its gradient leg: 0.1891 against A_base's
0.3528. `lambda_GAN` is a more direct lever on that quantity than `lr_D`, because it
scales the adversarial gradient G receives rather than changing how fast D learns.

**Grid.** A3 config at `lambda_GAN` in {1, 3, 10}. A3 at 1 is already run.

**Selection.** Among runs passing S1, S2, S3 and F, take the highest mean
`probe_hf_ratio`(18-20). `probe_hf_corr` is reported beside it and is **not** a tie
breaker - across four arms it sat at 0.0158-0.0264, so it cannot separate them. This
matters: HF ratio measures how much high-frequency energy exists, not whether it is in
the right place, so the selected run must not be described as having better texture
unless `hf_corr` also moves.

**Fallback triggers**, defined before the grid runs:

- *saturation*: S1 fails with mean `D_out_fake`(11-20) < 0.10 -> retry at `lr_D` 2.5e-5
- *too weak*: `D_out_real` growth from mean(1-3) to mean(18-20) < 10% -> retry at
  `lr_D` 1e-4. For reference, A1 (frozen) grew 4.0%, A3 grew 31.4%, A0 grew 92.5%.

**Criterion U is withdrawn as pass/fail.** Its `hf_corr` leg does not discriminate. Its
gradient leg does - 0.179 to 1.032 across arms - and it is the quantity this grid
manipulates, so `train_gan_l1_grad_ratio_param` and `probe_hf_corr` are both still
reported by `check_arms.py`, without a verdict attached. Withdrawing a criterion after
seeing results is recorded here deliberately rather than applied silently.

**Control arm.** `L1-only` is the A3 configuration with `lambda_GAN = 0` exactly. D is
still built, still trained, and still probed - it observes without influencing G. This
keeps every metric computable and comparable instead of removing D and losing them, and
it answers whether the adversarial term contributes anything at all.

**Final runs** for whichever configuration wins: N = 50 epochs, constant LR for epochs
1-35, linear decay to zero over 36-50 with the same factor applied to G and D, last
checkpoint taken as the result.

### Amendment, 2026-11-14: C redefined, M added, T extended, L1-only comparison

Added **after A3-g3 and A3-g10 finished**, and applied retrospectively to every arm.
Recorded here rather than applied silently.

**C is redefined and the normalized form is dropped.** The old C used
`deg_shuffle = 1 - (d_shuf - d_fake) / (d_real - d_fake)`, which divides by the
real/fake margin. In A3-g10 that margin reached zero, so the ratio diverged: epoch 9
read -115, epoch 20 read -17.8, and the bootstrap interval spanned several hundred
units. A3-g3 was affected too - its epoch 12 margin of 0.0031 produced a point estimate
of 47. The metric was failing, not the discriminator. Note the algebraic identity
`deg_shuffle x margin = d_real - d_shuf`, so the numerator was always well behaved and
only the normalization was unstable.

- **C**: raw probe `D(real_A, real_B) - D(shuf_A, real_B)`, per-patch, pooled over
  epochs 18-20, bootstrapped. Pass when the lower CI bound > 0.

The absolute 0.10 threshold goes with the normalized form and is not carried over; a
raw margin in D-output units has no arbitrary bar to clear, only a sign.

Re-scored under this definition, A3-g10 passes C at 0.155 [0.142, 0.171]. Its earlier
"FAIL" was an artefact. A1 still fails, at -0.073 [-0.088, -0.059] - the sign is
genuinely negative there, which is the shortcut finding, not an estimator problem.

**M is new and is post-hoc.** S1 and S2 were written to catch a discriminator that
*wins*. Neither detects the opposite failure. A3-g10 posts the healthiest-looking
`D_out_fake` of any arm, 0.347, and passes S1 comfortably - while its held-out real/fake
margin is -0.0066 [-0.017, +0.004], indistinguishable from zero, negative in 8 of 20
epochs. `D_out_fake` being high and D working are not the same statement, and reading
only one of the two outputs cannot tell them apart.

- **M**: raw probe `D(real_A, real_B) - D(real_A, fake_B)`, per-patch, pooled over
  epochs 18-20, bootstrapped. Pass when the lower CI bound > 0.

M and C are the same quantity against two different negatives, which is the point: they
ask whether D separates *unreal* from real, and *unaligned* from real. One number was
being asked to carry both questions, and the division coupled them so a failure in one
corrupted the reading of the other.

*Caveat recorded deliberately.* A raw margin is not invariant to D's output scale, and
that scale is not constant across arms: `sd(d_real)` over epochs 18-20 falls 0.181 ->
0.149 -> 0.105 across A3 -> A3-g3 -> A3-g10. The rank form `AUC(d_real > d_shuf)` gives
0.839 / 0.817 / 0.844, i.e. conditioning unchanged, where the raw margin gives
0.238 / 0.182 / 0.155 and suggests a 35% decline. The two forms therefore order the arms
differently on C. The raw form is adopted for its directness and because it keeps the
units interpretable; the AUC form is reported alongside so the disagreement is visible
rather than buried. **No pass/fail verdict rests on the AUC column.**

**U stays withdrawn.** `train_gan_l1_grad_ratio_param` and `probe_hf_corr` continue to
be reported without a verdict.

**T is extended to report a native-resolution figure.** `probe_hf_ratio` averages the
ten land bands, four of which are 10 m and six of which are upsampled from 20 m. Those
six cannot carry real detail at 10 m, so including them dilutes exactly the quantity T
exists to measure. T's threshold and verdict are unchanged and still use the ten-band
figure; `probe_hf_ratio_10m` over B2, B3, B4, B8 (indices 1, 2, 3, 7) is reported
beside it.

*Back-fill limits, recorded so the gaps in the table are not mistaken for results.*
Checkpoints are written every 5 epochs, so no arm has snapshots at epochs 18 or 19 and
the pooled 18-20 window cannot be reconstructed for any completed run. A0, A1, A3,
A3-g3 and A3-g10 persisted per-patch probe scores while training, so M and C are exact
for them. A_base predates that and has none; its M and C are reported as unavailable
rather than estimated. `probe_hf_ratio_10m` likewise did not exist during any completed
arm and can only be recovered at epoch 20, and only while that arm's generator
checkpoint survives on the training machine.

**L1-only reports S1-S3, M and C but is not scored on them.** With `lambda_GAN = 0` the
discriminator is an observer: it is built, trained and probed, but its gradient never
reaches G. Its D statistics describe a D watching a generator it did not shape, which is
a useful reference point and not a pass/fail question.

The epoch-15 early abort (`D_out_fake < 0.02`) is disabled for this arm for the same
reason. G receives no adversarial gradient, so it never learns to fool D and
`D_out_fake` is expected to collapse; aborting there would truncate the 18-20 window
that every remaining criterion is measured over. The abort is unchanged for all
`lambda_GAN > 0` arms.

**Pre-registered comparison, A3-g3 vs L1-only.** Single seed, so indicative only; the
verdict is not final until confirmed on the 3-seed finals. A3-g3 is preferred **iff all
five hold**:

1. band-pass correlation on the native 10 m bands is higher,
2. KID is lower,
3. `|PSD ratio - 1|` averaged over 30-100 m is smaller,
4. NDVI and NDWI MAE are both within 5% of L1-only,
5. `val_L1`(18-20) <= 1.10 x L1-only.

This is a conjunction by design. The adversarial term has to show a texture gain that is
*in the right place* (1, 3), distributionally real (2), and free of a spectral-index
cost (4), at a fidelity price no worse than the tolerance already in F (5). Any single
one of these failing means the GAN is not earning its place.

**F's reference changes for the final runs.** F was defined against A_base, a
configuration that fails every stability criterion. L1-only is the correct fidelity
reference: it is the same generator and the same schedule with the adversarial term
switched off, so `1.10 x L1-only` prices exactly what the GAN costs. The arm table above
keeps the A_base limit, since those arms were scored against it.

*Not yet implemented.* KID, the band-pass correlation, the PSD ratio and the NDVI/NDWI
MAE are evaluation-time metrics computed after both runs finish; no code for them exists
at the time of writing. They are registered here before L1-only launches so the
comparison cannot be reverse-engineered from the result.

*Dependency.* All four are computed from generator outputs, so the comparison requires
A3-g3's epoch-20 `netG` to still be on the training machine. Checkpoints are not in the
repository. If it has been deleted, A3-g3 must be rerun at seed 42 before the comparison
can be made - the arm is reproducible to the windowed means but not bit-identical, so a
rerun is a new sample, not a recovery of the old one.

### Amendment, 2026-11-14 (second): verdict, T retired, finals changed

Written **after** the L1-only control finished and the registered primary was computed.
The verdict below follows the rule exactly as registered above; nothing was reweighted
after seeing it.

**Verdict (indicative): L1-only is preferred over A3-g3.** The primary fails.

| role | metric | A3-g3 | L1-only | |
|---|---|---|---|---|
| primary | band-pass corr, DoG sigma 2-8, native 10 m | 0.1481 | **0.1821** | FAIL, -18.7% |
| guard | `val_L1`, mean epochs 18-20, limit 1.05x | 0.07879 | 0.07513 | pass, limit 0.07889 |
| guard | NDVI / NDWI MAE and bias | - | - | not implemented |

**Indicative, not final.** One seed per arm, and the primary is a single epoch whose
trajectory scatters about 15% epoch to epoch against an 18.7% gap. The direction is
consistent across two independent scale bands and across the whole lambda ladder, which
is why it is reported at all; the 3-seed finals decide it. The `val_L1` guard at the
tightened 1.05x tolerance passes by **0.0001**, which is inside noise and should be read
as "not clearly worse" rather than as a pass.

The primary decides, so the pending NDVI/NDWI guard and the reported metrics (KID, PSD,
HF ratio, `hf_corr`) cannot reverse it. They are still worth computing to characterise
*how* the two differ, and that work is now descriptive rather than selective.

**The estimator is epoch 20, not the 18-20 window.** `checkpoint_every = 5`, so no arm
has snapshots at epochs 18 or 19 and the window cannot be reconstructed for a metric
added after the fact. It is the same single epoch for every arm, and the probe is
deterministic given the weights - the backfill reproduced every previously logged
epoch-20 figure to 0.0% - so there is no estimator noise. There is still trajectory
noise: `probe_hf_corr` scatters about 15% epoch to epoch. The -18.7% gap sits well
outside that, and the 3-seed finals will settle it properly. The `val_L1` guard does use
the registered 18-20 mean.

**The headline result.** Across lambda_GAN in {0, 1, 3, 10}, with the discriminator
configuration held fixed, band-pass energy rises and band-pass correlation falls,
monotonically, with no exception:

| lambda_GAN | 20-80 m ratio | 20-80 m corr | 10-30 m ratio | 10-30 m corr |
|---|---|---|---|---|
| 0 (L1-only) | 0.4929 | **0.1821** | 0.1416 | **0.0423** |
| 1 (A3) | 0.9312 | 0.1613 | 0.4410 | 0.0251 |
| 3 (A3-g3) | 1.1946 | 0.1481 | 0.6786 | 0.0206 |
| 10 (A3-g10) | 1.2069 | 0.1276 | 0.7911 | 0.0139 |
| | r = -0.925 | | r = -0.981 | |

Two independently defined scale bands, same sign, both near -1. Three further points:

- Correlation at 20-80 m is roughly 4x that at 10-30 m. SAR carries medium-scale
  structure and very little fine texture, which is what the corrected PSD says
  independently (20-35% of target power at 640 m, about 1% at 25 m).
- The adversarial penalty grows as the band gets finer: A3-g3 loses 18.7% at 20-80 m
  and 51.3% at 10-30 m; A3-g10 loses 29.9% and 67.1%.
- At lambda 3 and 10 the band-pass energy ratio **exceeds 1.0** (1.19, 1.21). Those arms
  emit more 20-80 m structure than the targets contain: over-generation.

**Correlation alone understates what the adversarial term contributes.** Decomposing the
predicted band-pass field into the part aligned with the target and the part orthogonal
to it, both as a fraction of the target's band-pass standard deviation:

| lambda_GAN | rho | ratio | correct = rho x ratio | wrong = sqrt(1-rho^2) x ratio |
|---|---|---|---|---|
| 0 (L1-only) | 0.1821 | 0.4929 | 0.0898 | 0.4847 |
| 1 (A3) | 0.1613 | 0.9312 | 0.1502 (+67%) | 0.9190 (+90%) |
| 3 (A3-g3) | 0.1481 | 1.1946 | **0.1769 (+97%)** | 1.1814 (+144%) |
| 10 (A3-g10) | 0.1276 | 1.2069 | 0.1540 (+72%) | 1.1970 (+147%) |

These are **standard-deviation (amplitude) units, not power**; squaring gives the
variance share, which is 0.008 for L1-only against 0.031 for A3-g3.

So the adversarial term does recover real structure - A3-g3 reproduces roughly twice as
much correctly oriented 20-80 m amplitude as L1-only, and the correct component **peaks
at lambda 3** before falling again at lambda 10. Correlation declines because the
orthogonal component grows faster than the aligned one, not because the aligned one is
absent. The honest statement is that the adversarial term adds both true and false
structure, and adds false structure faster.

A3 at lambda 1 reaches a band-pass energy ratio of 0.9312, the closest any arm gets to
the target spectrum, and still correlates worse than L1-only. Matching the energy
spectrum and being correct are separable, which is the direct reason T is retired below.

A_base scores second on the primary (0.1696) with a near-L1 energy ratio (0.5131),
consistent with its discriminator having saturated into irrelevance. It is corroboration
only: A_base, A0 and A1 differ from the lambda ladder in D configuration as well, so they
are not additional points on the same curve.

**Criterion T is retired as pass/fail.** T required `probe_hf_ratio` >= A_base + 0.05,
i.e. it scored high-frequency *energy*. L1-only fails T at 0.1542 while being the best
arm on the registered primary and on `val_L1`. Applied as written, the selection rule
"highest `probe_hf_ratio` among arms passing S1-S3 and F" would have chosen A3-g10 - the
arm with the lowest correlation at both scales and a discriminator at chance on M. T
selects for hallucination. The 2026-11-08 amendment already warned that a selected run
"must not be described as having better texture unless `hf_corr` also moves"; this is
that warning coming due.

T is replaced by:

- **T (new)**: `probe_bp_corr_10m`, DoG sigma 2 minus sigma 8, bands B2/B3/B4/B8.
  Reported for every arm. No absolute threshold - it is the primary of a pairwise
  comparison, not a bar to clear.
- `probe_hf_ratio_10m`, `probe_hf_corr_10m` and `probe_bp_ratio_10m` are reported
  alongside so that energy and correctness stay visible as separate quantities.

Retiring a criterion after seeing the result it decides is recorded here deliberately.
The verdict above does not depend on it: T was never part of the A3-g3 vs L1-only rule.

**Final runs change to two configurations, not one.** Originally the finals were "the
winning configuration". That no longer makes sense: the comparison *is* the result, and
a claim that the adversarial term does not help needs an interval on both sides of it.

- **L1-only and A3-g3, 3 seeds each, N = 50 epochs**, constant LR for epochs 1-35,
  linear decay to zero over 36-50 applied equally to G and D, last checkpoint as the
  result.
- Seeds 42, 43, 44, fixed in advance.
- `probe_bp_corr_10m` and `probe_bp_ratio_10m` are logged by the probe every epoch, so
  the finals get the registered 48-50 window directly from `history.csv`. No snapshot
  backfill is needed and `checkpoint_every` stays at 5.
- Pre-registered abort, carried over: if any A3-g3 seed's M falls to chance over its
  scoring window, that seed's texture numbers are reported as non-adversarial and
  excluded from any claim about what the discriminator contributed.

**SSIM is not a blocker.** It is inert as configured - 86-100% of 11x11 windows sit
below sqrt(C2), and the normalised and DN choices of `data_range` are the identical
constraint, so no faithful value fixes it. It is excluded from the final method rather
than repaired, and every arm ran with `use_ssim=False` and `use_lpips=False`, which
matches what the finals will run. Recorded as a limitation, not an open task.

### Amendment, 2026-11-14 (third): frozen spec for KID and the spectral indices

Written **before** either metric was computed, so the choices below cannot be tuned to a
result. Both are descriptive: the verdict above is already settled by the primary.

**Split.** Both are computed on the **full validation split**, not the 128-patch probe
and not the test split. The arms were selected on validation; test stays untouched until
the finals are reported.

**Checkpoint.** Epoch 20 `netG` for every arm, the same epoch the primary used.

**KID rather than FID.** FID estimates a 2048x2048 covariance; the splits here are a few
thousand patches, so it is strongly biased and N-dependent, and two runs scored on
different N are not comparable. KID is an unbiased MMD estimator with a usable spread
across subsets. FID is not reported.

- `torchmetrics.image.kid.KernelInceptionDistance`, `subset_size` and `subsets` written
  into the output JSON with the result.
- Reported as mean +- std across subsets. A bare point estimate is not reported.
- **Two channel triples**, because Inception takes three and the data has thirteen:
  true colour B4/B3/B2, and false colour B8/B4/B3. The second brings the NIR band into
  the measurement; all four bands are native 10 m. Seven of thirteen bands remain
  unmeasured by KID and that is stated with the number.
- 8-bit mapping from **training-split p2-p98 windows per band**, frozen in
  `kid_stretch.json` and never derived from validation or test. B4/B3/B2 reuse the
  windows already used for every figure in the thesis; B8 is added by the same recipe.
- Resize 256 -> 299 bilinear, `antialias=True`. The resampling choice measurably moves
  KID, so it is recorded rather than left to a default.

**NDVI and NDWI.**

- `NDVI = (B8 - B4) / (B8 + B4)`, `NDWI = (B3 - B8) / (B3 + B8)`. Indices 7, 3, 2 in the
  13-band layout; all three bands are native 10 m.
- Computed in **reflectance**, after the `S2_clip.json` inverse. A ratio is not invariant
  to the affine map to [-1, 1], so computing it in normalised space would give a
  plausible-looking number that means nothing.
- Denominator guard: pixels where the ground-truth sum falls below a fixed DN floor are
  excluded, and **the excluded fraction is reported**. Clamping silently is not an option
  because the clamp would land differently for a blurry and a sharp prediction.
- **MAE and signed bias are both reported.** MAE alone cannot distinguish a model that
  scatters around the truth from one that is consistently high or low, and an index
  built from a regression-to-the-mean predictor is expected to be biased toward zero.
- Reported **split by ground-truth water**, thresholded at NDWI > 0, as well as pooled.
  NDWI is most informative over water and SAR is most distinctive there, so a pooled
  mean would let a model that is right on land and wrong on water hide.

### Amendment, 2026-11-14 (fourth): cuDNN autotuning enabled for the final runs

Decided **before any final run started**, and applied uniformly to all nine.

`cudnn.deterministic=True` / `benchmark=False` were set to make config comparisons
exact. They never achieved that. Those flags constrain cuDNN convolution algorithms
only; the remaining CUDA reductions and atomics still accumulate in an unspecified
order, and float addition is not associative. The reproduction check in `check_arms.py`
measures the result directly - two A_base runs at seed 42, same code and data, differ
after a single epoch:

| metric | run 1 | run 2 | diff |
|---|---|---|---|
| `train_G_L1_raw` | 0.106306 | 0.106631 | 3.26e-04 |
| `train_D_out_fake` | 0.222166 | 0.218416 | 3.75e-03 |
| `train_G_GAN` | 0.690076 | 0.695282 | 5.21e-03 |

So the setting cost throughput for a guarantee that was never in force. It is now
`deterministic=False`, `benchmark=True`. Input shapes are constant - 256x256, batch 16,
`drop_last=True` - which is the case autotuning is designed for, worth roughly 10-25%.

Scope and cost:

- **All nine final runs use the new setting.** Mixing it within the finals would
  confound the comparison they exist to make.
- The seven 20-epoch arms ran with the old setting. Any numeric comparison between the
  arm study and the finals carries that caveat, though the effect is of order 1e-6 per
  operation, far below the seed-to-seed spread the finals are measuring.
- Conclusions rest on windowed means over the last three epochs, which reproduced to
  0.07% even under the old setting.
- AMP and `channels_last` were considered and rejected: both change numerics enough to
  plausibly affect GAN stability, which would make the finals test a different method
  than the arms did.

### Amendment, 2026-11-29: finals verdict (validation)

Written after the nine finals finished and were scored on the **full validation split**
(3,138 patches, epoch 50, `eval_kid_indices.py`, `compare_finals_val.py`). The test split
has not been touched. All nine runs completed 50 epochs; the LR schedule was applied as
registered; no pre-registered abort fired (A3-g3 M = 0.05-0.07, CI lower bound > 0 in
every seed).

**Verdict: L1-only is preferred over A3-g3.** This replaces the indicative verdict of
2026-11-14: three seeds, full split, the primary fails in every seed.

| role | metric | A3-g3 | L1-only | paired diff, 95% t-CI (n=3) | |
|---|---|---|---|---|---|
| primary | band-pass corr, native 10 m | 0.1489 +- 0.0017 | **0.1844 +- 0.0051** | -19.3% [-26.7, -11.8] | FAIL 3/3 |
| guard | L1 | 0.07601 | 0.07263 | +4.7% [+1.3, +8.0] | pass, limit 0.07626 |
| guard | NDVI MAE | 0.13964 | 0.13396 | +4.2% [+1.5, +7.0] | pass, limit 0.14065 |
| guard | NDWI MAE | 0.11811 | 0.11232 | +5.1% [+3.6, +6.7] | fail, limit 0.11794 |

All three guards sit at the 5% tolerance; their intervals straddle it. They are reported
as "at the tolerance edge", not as clean passes or failures. The primary decides.

**Perception side (reported, no verdict).** A3-g3 is more Sentinel-2-like on KID: true
colour 0.1002 vs 0.1240 (-19.3%, 3/3 seeds), false colour 0.0751 vs 0.1077 (-30.3%,
3/3 seeds). **A3 (lambda 1) is no better than L1-only on KID** (-0.3% and +4.8%) while
being worse on the primary (-20.0%), so it is dominated on both axes. A3-g3 is the only
adversarial configuration that buys anything on the perceptual side.

**Water is the one class where the adversarial term helps.** Per ground-truth class:

| class (val pixel share) | L1-only L1 | A3-g3 L1 | diff |
|---|---|---|---|
| water (9.1%) | 0.0755 | 0.0668 | -11.5%, CI includes 0, 3/3 seeds |
| dense vegetation (38.8%) | 0.0614 | 0.0660 | +7.5% |
| sparse vegetation (32.5%) | 0.0635 | 0.0685 | +7.9% |
| bare / urban (19.5%) | 0.1089 | 0.1127 | +3.5%, CI includes 0 |

NDWI MAE over water agrees: 0.2396 vs 0.2735 (-12.4%, CI upper bound -0.0001). L1-only
under-predicts water strongly (NDWI bias over water -0.164 vs -0.116). Suggestive, not
established: the intervals are wide and val has only three water-dominated scenes.

**Corrections to the 20-epoch, single-seed findings.**

1. *The lambda ladder within lambda > 0 does not replicate.* A3 and A3-g3 are
   indistinguishable on the primary (0.1475 vs 0.1489). What holds is lambda 0 versus
   lambda > 0. The r = -0.93 dose-response is a 20-epoch single-seed observation.
2. *Absolute band-pass energy ratios are estimator-dependent.* The ratio is a mean of
   per-patch ratios and is pulled up by low-texture patches. The 128-patch probe gives
   0.51 / 1.01 / 1.05 for L1-only / A3 / A3-g3; the full split gives 0.66 / 1.26 / 1.31.
   The **relative** statement is stable - the adversarial arms carry about twice
   L1-only's band-pass energy on both estimators - but whether any arm exceeds the
   target spectrum cannot be claimed from this metric. "Over-generation" is withdrawn as
   an absolute claim.
3. *The index guards narrowed with training.* At 20 epochs A3-g3 was +11.7% (NDVI) and
   +8.6% (NDWI); at 50 epochs +4.2% and +5.1%.

**What replicates.** The primary gap (-18.7% at 20 epochs, -19.3% here); the 10-30 m
penalty (-51% then, -60% here); the decomposition into more correct and more wrong
band-pass structure (both +66-100%, 3/3 seeds); KID favouring A3-g3.

**Probe vs full split.** Per-run band-pass correlation agrees at r = +0.953 across the
nine runs; the probe understated L1-only's lead (-13.8% vs -19.3%). Full-split figures
are the reported ones.

**Validation plateau.** About 85% of the achievable val-L1 improvement happens in
epoch 1. Val L1 is flat from roughly epoch 20 (best epochs 11-48, epoch 50 within 0.7-1.2%
of each run's best) while train L1 falls to 0.047-0.050. The full-split recomputation
reproduces `history.csv` val L1 to five decimals, so this is not a validation-loop
artefact. All nine runs converge to 0.072-0.077 regardless of configuration, which points
to a ceiling set by the data - information SAR does not carry, and only 192 training
scenes - rather than by the model or the schedule.

**Split composition.** Scenes are disjoint across splits (0 shared) and seasons are
balanced, but val and test are greener and less bare than train (dense vegetation
25 / 39 / 35%, bare-urban 32 / 20 / 20% for train / val / test; `split_composition.py`).
Bare-urban is the hardest class for every arm. Reweighting val per-class L1 to the
training mix raises it by about 8% for every arm (L1-only 0.0726 -> 0.0788, A3-g3
0.0760 -> 0.0820), so absolute val and test errors are somewhat optimistic; the ranking
is unchanged. Test has only one water-dominated scene. Not re-split, since that would
invalidate every comparison; recorded as a limitation.

**Next and last.** The nine finals are scored on the test split once, with
`FINALS=1 SPLIT=test python eval_kid_indices.py`, which refuses to overwrite an existing
test result. No decision depends on the test numbers.

### Amendment, 2026-11-29 (second): diagnostic test re-run

Written **before** the re-run. The test split was scored once as registered; the verdict
replicated (primary -24.5%, 3/3 seeds). A no-skill baseline (`baselines.py`: per-band
training median, globally and per season) then showed that pixel-level skill collapses
on test: L1 skill vs the per-season baseline is +0.22 / +0.18 on val but +0.02 / -0.01 on
test for L1-only / A3-g3, while NDVI and NDWI skill stay clearly positive (+0.20 to
+0.27 on test).

Two explanations are tested, both purely descriptive:

1. **Atmospheric bands dilute L1.** B1, B9 and B10 describe aerosol, water vapour and
   cirrus, not the surface SAR observes. L1 is now also reported over the ten surface
   bands (`L1_land_bands`) and per band.
2. **A few unusual test scenes dominate.** The baseline's own error on NDWI > 0 pixels is
   0.34 on test against 0.19 on val, consistent with bright snow or ice being counted as
   "water" by the NDWI proxy. `scene_diagnostics.py` reports per-scene skill and the
   mean visible brightness of NDWI > 0 pixels per scene, and pooled skill with the worst
   scenes and any bright-"water" scenes removed.

The re-run uses `FORCE=1` to regenerate the test outputs with these extra fields. It
recomputes the same models on the same patches; no model, threshold or selection is
changed, and the registered verdict is not revisited. Any scene exclusion is reported as
a sensitivity analysis alongside the full-split figure, never in place of it.

**Results** (`reports/scene_diagnostics_*.txt`, panels in `reports/scenes/`):

1. *Atmospheric bands: refuted.* Test skill is +0.02 over all 13 bands and +0.02 over
   the ten surface bands.
2. *One snow scene: confirmed.* `ROIs1158_spring_26` (132 patches) has 54% of pixels at
   NDWI > 0 with mean visible brightness 7,434 DN; the SWIR composite is cyan, i.e. snow,
   not cloud or water. Baseline L1 there is 0.78, about ten times a typical scene, and
   both models are equally wrong: they reproduce the lake outlines SAR sees and paint a
   snow-free landscape around them. Dry snow is largely transparent at C-band, so its
   presence is not observable from the input. It carries about a third of every method's
   pooled test error.
3. *Not the whole story.* Without that scene test skill is +0.05 / +0.01; without it and
   `ROIs2017_winter_69`, +0.11 / +0.06; val is +0.22 / +0.18. L1-only is worse than the
   per-season baseline on 13 of 30 test scenes and 7 of 30 val scenes. Median per-scene
   skill is +0.07 (test) and +0.13 (val).
4. *Losing scenes look like a colour problem, not a land-cover problem.* In
   `winter_69` and `fall_19` the SWIR composite of the ground truth is crisp and shows
   vegetation and fields, while the true-colour ground truth is washed out and grey -
   the visual signature of atmospheric haze, which scatters short wavelengths. SEN12MS
   provides Level-1C top-of-atmosphere reflectance, so haze is part of the target and
   cannot be inferred from SAR. The models predict clear-sky colours for the correct land
   cover; the per-season median, itself an average over hazy and clear days, scores
   better. This is a visual interpretation: pooled per-band test skill is near zero in
   every band, but that figure is dominated by the snow scene and cannot isolate haze.
5. *The verdict holds scene by scene.* A3-g3 is worse than L1-only in 26 of 30 scenes on
   both val and test.

Reported as: full-split figures, plus a sensitivity line without the snow scene labelled
as a target the input cannot observe. Snow and haze screening of the ground truth is
future work.

### Amendment, 2026-11-29 (third): 10-band ablation, registered before any run

**Question.** Does dropping the atmospheric bands B1 (aerosol), B9 (water vapour) and B10
(cirrus) from the generator's output change performance on the ten surface bands?

**Design.** L1-only and A3-g3, seeds 42/43/44, exactly the finals configuration and N = 50
schedule. The only change is the target layout: ten bands instead of thirteen.

- Bands are selected at load time from the same 13-band arrays (`bands.py`,
  `S2_BANDS=10`), so the scene split, patches, normalization constants and probe patches
  are identical. Every band index in training, probe and evaluation is looked up by name;
  training asserts the selected channels against `y_val.npy` before starting. The 13-band
  layout resolves to the previous hard-coded indices (verified), so existing results and
  re-runs are unaffected.
- For A3-g3 the discriminator input shrinks from 15 to 12 channels (2,773,953 parameters
  instead of 2,777,025). This is inherent to the change, not a separate factor.
- Seeds are replicates, not pairs: the output layer differs, so initialisation differs.
- Run directories carry a `_b10` suffix; the 13-band finals are not touched.

**Evaluation.** Both layouts are scored on the **ten bands they share**, full validation
split, epoch 50 (`COMMON10=1` for the 13-band models; implicit for the 10-band ones;
outputs `*_c10.json`). Compared with `compare_bands.py`: mean +- sd per layout and a Welch
95% interval on the 10-band minus 13-band difference, n = 3 each.

- Primary: L1 over the ten bands, and band-pass correlation on the native 10 m bands.
- Reported: KID, NDVI/NDWI MAE, per-class and per-band L1.
- An effect is claimed for a metric only if its Welch interval excludes zero; otherwise
  "no detectable effect". With n = 3 the interval is wide, so a null is a statement about
  effects larger than that interval, not proof of no effect.

**Status.** An ablation, not a selection: the 13-band finals stay the reported main
result whatever this shows. Expectation, stated in advance: small or null, since skill
over all 13 bands and over the ten surface bands was already identical (+0.22 / +0.22 on
val, +0.02 / +0.02 on test).

**Test split.** Scored once per layout on the common ten bands after the validation
comparison is complete. For the 13-band models this is a new scoring of the same models
on a band subset, written to separate `_c10` files; it decides nothing.

**Result, validation** (`reports/compare_bands_val.txt`). All six 10-band runs completed
50 epochs. **No metric shows a detectable effect for either arm**: every Welch interval
includes zero.

| 10-band minus 13-band | L1-only | A3-g3 |
|---|---|---|
| L1, ten bands | -0.7% [-2.7, +1.3] | -1.6% [-4.1, +0.9] |
| band-pass corr, native 10 m | -0.2% [-6.7, +6.2] | -3.4% [-12.1, +5.3] |
| NDVI / NDWI MAE | -0.8% / -0.5% | +0.0% / +1.2% |
| KID true colour | -9.2% | +17.9% (opposite sign, wide) |

So effects larger than roughly 3-4% on L1 and 6-12% on band-pass correlation are ruled
out; the atmospheric bands neither help nor hurt training measurably, matching the
expectation stated above. One untested observation: per-band L1 is slightly lower with
ten bands in B2-B5 for both arms (B2 -4.7% / -5.0%), and unchanged from B6 onward. It is
consistent in direction but not covered by the registered test and is not claimed.

The main verdict replicates inside the 10-band layout: A3-g3 vs L1-only band-pass
correlation 0.1438 vs 0.1840 (-21.8%), L1 +3.6%.

**Result, test** (`reports/compare_bands_test.txt`, scored once). Same conclusion: every
interval includes zero for both arms. L1 -0.8% (L1-only) and -0.6% (A3-g3); band-pass
correlation -0.3% and -1.4%; NDVI/NDWI within 1.5%. The visible-band pattern seen on
validation does not reappear: on test, B2-B5 differ by under 1% in either direction.
Within the 10-band layout the main verdict holds again: band-pass correlation 0.1599
(A3-g3) vs 0.2140 (L1-only), -25.3%.

**Conclusion of the ablation.** Dropping B1, B9 and B10 has no detectable effect on the
ten surface bands, on validation or test, for either configuration. The 13-band output
layout is not a confound for any result in this document.

### Amendment, 2026-12-05: where does the train/val gap come from? Registered before scoring

**Question.** Every run shows train L1 falling to about 0.047 while val L1 plateaus near
0.072. Is that gap scene novelty - the model works but cannot transfer to unseen scenes -
or something in the setup that also limits it on familiar scenes? The same measurement
also quantifies how much a patch-level random split, as opposed to the scene split used
here, would flatter reported scores.

**Sets** (`prepare_scene_holdout.py`, 1,500 patches each). The prepared data uses 18% of
SEN12MS, so the remaining patches of the 192 training scenes were never trained on:

| set | content |
|---|---|
| `train_sample` | patches the models trained on, evenly spaced through `X_train` |
| `holdout_overlap` | unused patches of training scenes that partly overlap a training patch (geographic bounds) |
| `holdout_disjoint` | unused patches of training scenes sharing no pixels with any training patch |
| `val`, `test` | unseen scenes, already scored |

Same preprocessing as the original preparation, same hash order for selection. All sets
are scored with `eval_kid_indices.py` in eval mode on the nine 13-band finals at epoch 50,
and against the per-season median baseline (`baselines.py`).

**Registered reading** (`compare_holdout.py`). For each set, the position of its L1
between `train_sample` (0) and `val` (1), per seed:

- `holdout_disjoint` below 0.5: the val gap is mostly scene novelty, and the model does
  generalise to new pixels of familiar scenes. The pipeline is working; the limit is
  scene diversity.
- `holdout_disjoint` at 0.5 or above: the model does not generalise well even within
  familiar scenes, so the gap is not explained by scene novelty and the setup is
  investigated further before any claim about data limits is made.
- `holdout_overlap` vs `val`: the reduction in L1 a patch-level random split would report
  relative to a scene split. Descriptive; reported as the leakage inflation.

None of these sets is used for any selection; the finals verdict is not revisited.

**Result** (`reports/compare_holdout.txt`). 117,312 unused patches exist in the training
scenes. SEN12MS patches overlap their neighbours by up to 50%: the overlap set averages
41% shared area with its nearest training patch.

| set | L1-only L1 | skill vs per-season baseline |
|---|---|---|
| `train_sample` (seen) | 0.0429 | +0.58 |
| `holdout_overlap` | 0.0624 | +0.37 |
| `holdout_disjoint` | 0.0729 | +0.29 |
| `val` | 0.0726 | +0.22 |
| `test` | 0.1027 | +0.02 |

*Registered reading: the gap is not mostly scene novelty.* `holdout_disjoint` sits at
0.95-1.01 between seen patches and val on L1, for all three arms and every seed. On the
difficulty-adjusted skill scale it sits at about 0.8. New patches of training scenes - same
acquisition, season and atmosphere - are nearly as hard as unseen scenes. The fall in
training L1 after the first epochs is memorisation of individual patches, which does not
transfer even to non-overlapping neighbours in the same scene.

*Corrections.* This supersedes two earlier statements. (1) The 2026-11-29 "Validation
plateau" paragraph attributed the ceiling partly to "only 192 training scenes"; scene count
accounts for at most about a fifth of the gap. (2) Augmentation was argued not to help
because it adds no new scenes; since the excess is patch-level memorisation, augmentation
and regularisation are plausible levers after all. The generator is unregularised: no
dropout (`use_dropout=False`), no weight decay, no augmentation.

*No sign of a pipeline fault.* Eval-mode L1 on seen patches (0.043) matches the train-mode
training loss (0.047-0.050), so BatchNorm and evaluation behave; the independent same-scene
holdout agrees with val; every unseen set shows positive skill except test, whose shortfall
was traced to specific scenes.

*Structure ceiling on seen data.* Band-pass correlation is only 0.27 even on training
patches. Mid-scale structure is not reproduced even where the model can memorise, so its
absence on unseen data is not a generalisation failure.

*Random-split inflation.* Within the same 192 scenes, overlapping patches score 14% lower
L1 than disjoint ones (skill +0.37 vs +0.29). Against val, a patch-level split would report
14-17% lower L1 and 34% higher band-pass correlation. Results on SEN12MS from patch-level
splits are therefore optimistic by roughly that margin.

*Verdict.* L1-only leads A3 and A3-g3 on L1, band-pass correlation and NDVI/NDWI in every
set, including seen patches.

Per the registered reading, the next step is to test whether the patch-level memorisation
can be reduced in a way that lowers held-out error - not merely training error - before any
claim about data limits is made.


**Known untested factor.** The 100-epoch reference run ended at a +81% train/val gap
with val L1 flat from epoch 20. Augmentation is the one intervention never tried in this
project and it is not part of this grid. The N = 50 final runs will carry a substantial
gap; that is a limitation to state, not a result to explain away.

**SSIM caveat for reporting.** The evaluation script uses `data_range = 10000`, giving
sqrt(C2) = 300 DN against a typical local std near 100 DN, so 86-100% of SSIM windows
have their contrast and structure terms saturated to 1. Reported SSIM is close to a
luminance-only metric. Per-band-standardized SSIM and per-band-range PSNR columns are
added alongside the fixed-range ones rather than replacing them.

### Amendment, 2026-12-05 (second): which scales the structure metrics measure (label correction)

The band-pass metric was labelled "20-80 m" and the high-pass "10-30 m". Those are the
blur widths (sigma 2 and 8 px; sigma 1 px), not the size of the structures scored.
Response to stripe patterns, same truncated kernels as `arm_probe.py` (numpy):

| filter | keeps at least half the amplitude | peak |
|---|---|---|
| band-pass, DoG sigma 2-8 | repeat distance 92-476 m | 208 m (gain 0.78) |
| high-pass, sigma 1 | repeat distance below 53 m | - |

In object terms the band-pass scores features roughly 50-250 m wide (fields, blocks,
river reaches); the high-pass scores 1-3 px texture. All numbers and verdicts stand; only
the labels change. Read "20-80 m" and "10-30 m" earlier in this file and in
`findings_arms_summary.md` this way. `test_probe_metrics.py` checks the response on the
torch implementation.

### Amendment, 2026-12-05 (third): corrections after an external audit

Post-hoc, recorded for tracing. An external review of this file and the saved results was
checked claim by claim against the code and data. Earlier text is left as written; where it
conflicts with the table below, the table wins. Numbers and the registered verdict
(L1-only preferred over A3-g3) are unaffected unless stated.

| # | earlier statement (where) | correction |
|---|---|---|
| 1 | holdout reading: "gap is not mostly scene novelty", "scene count accounts for at most about a fifth", random-split inflation 14-17% L1 / 34% band-pass "for SEN12MS" (2026-12-05) | **Withdrawn.** The holdout sets are season-unbalanced: `holdout_overlap` 94.7% fall, `holdout_disjoint` 84.3% fall, neither has winter; `train_sample` 23-26% per season. Cause: unused patches were taken in one global hash order after the original per-season selection; fall is the largest season, so its cut-off is lowest (fall 0.128, summer 0.174, spring 0.196, winter 0.249) and the sets were filled from hashes 0.128-0.198. They also span 103 / 130 scenes vs 192. **Kept:** seen patches 0.043 vs new non-overlapping same-scene patches 0.073 L1, skill +0.58 vs +0.29 at equal baseline error (0.102): the models fit their own training patches far better than any new patch. Overlap leakage is real here; its general size is not established. |
| 2 | "correct / wrong" band-pass decomposition, +66-100% (2026-11-14 second; "What replicates", 2026-11-29) | **Withdrawn.** `compare_finals.py:43-44` multiplies the window means of correlation and ratio; mean(rho) x mean(q) != mean(rho q). Replaced by the pooled cross-spectral estimators of the next amendment. |
| 3 | "band-pass energy ratio" (throughout) | The ratio is a **standard-deviation (amplitude) ratio** (`eval_kid_indices.py:207`, `arm_probe.py`). A3-g3's ~2x amplitude is ~4-5x energy. "Mostly not aligned with the target" holds for **both** arms: at rho ~ 0.2 about 4% of the predicted band-pass variance lines up. |
| 4 | "Seven of thirteen bands remain unmeasured by KID" (2026-11-14 third) | The two triples share B3 and B4: KID covers 4 bands, **9 of 13** are unmeasured. KID is also permutation-invariant: shuffling outputs between locations leaves it unchanged. |
| 5 | SSIM "inert", "saturated to 1" (2026-11-14 second; 2026-12-05) | **Withdrawn wording.** With C2 = (0.03 x 10000)^2, two unrelated windows of std 100 DN give a contrast-structure term of 0.82; a perfect match gives 1.0. SSIM is compressed, not constant. Excluding it from the method stays a choice. |
| 6 | "ceiling set by the data" (validation plateau, 2026-11-29); "structure ceiling on seen data" (2026-12-05) | Reworded: band-pass correlation 0.27 on training patches is the level **these models reached**. Loss, optimisation, architecture, registration and the S1/S2 time gap (same meteorological season, up to about 3 months) are not separated. |
| 7 | snow scene "not observable", haze explains losing scenes (2026-11-29 second) | Plausible mechanisms, not causal findings (wet/dry snow and acquisition dates unknown). Without the snow scene, test skill is still only +0.05 vs +0.22 on val; L1-only is below the per-season baseline on 13 of 30 test scenes. |
| 8 | NDVI/NDWI skill +0.20 to +0.42 | Measured against indices computed from per-season **median bands** (`baselines.py:116`), which is not the best constant index predictor. Example: pixels (B4, B8) = (0.04, 0.40), (0.10, 0.20), (0.30, 0.32) give NDVI-of-medians 0.52 but median NDVI 0.33. The median-index constant is added in Block A. |
| 9 | seed t-intervals and patch bootstraps as the uncertainty | Seed intervals (n = 3) describe training variation on this split only. Diagnostic re-aggregation of the saved test per-patch L1 (13-band finals on the ten common bands): L1-only level 0.113-0.125 resampling patches vs 0.081-0.190 resampling scenes (9x wider); A3-g3 - L1-only L1 +3.2%, scene CI [+0.0025, +0.0049], worse in 26/30 scenes (survives); NDVI MAE +1.7%, patch CI excludes 0 but scene CI [-0.0020, +0.0071] does not. Guard "PASS" labels are point-estimate statements. |
| 10 | finals primary estimator | Registered as the probe window 48-50 (-13.8%); the 2026-11-29 table reports full-split epoch 50 (-19.3%). Same verdict; recorded as a deviation. |
| 11 | test split as untouched confirmation | Test results have informed follow-up analyses (diagnostic re-run, scene diagnostics). Further test-based analyses are diagnostic or replication, not fresh confirmation. |
| 12 | "effectively non-adversarial" from a pinned `G_GAN` (`code_review_report.md:116`, `:1006`) | A constant LSGAN loss does not imply zero generator gradient; the measured `train_gan_l1_grad_ratio_param` is the evidence. |
| 13 | F1/F2 plan, "about 117k patches, order of 500 GB" (CLAUDE.md) | All patches of the 192 training scenes are 143,009 (117,312 unused + 25,697 used), about 562 GB float32. F1/F2 leave the core plan (`paper_plan.md`). |
| 14 | old manuscript cloud-removal comparison (`MDPI_manuscript/results.tex:155-173`) | Invalid, as already found in `code_review_report.md:475-483`. Ebel et al. (IEEE TGRS 2021, p. 5) confirm SEN12MS-CR's cloud-free targets are SEN12MS patches; the old model trained on a patch-level split of all winter patches and was tested on 2,000 random SEN12MS-CR winter patches with no exclusion, against numbers from the official 7,893-patch split. Removed; old winter results are not mixed with this study. |

### Amendment, 2026-12-05 (fourth): Block A registered before scoring

Written **before** any Block A number exists. Block A re-analyses the nine 13-band finals
(epoch 50) on val and test. No training, no selection; the registered verdict is not
revisited. Test outputs are diagnostic (correction 11). Plan context: `paper_plan.md`.

**Scripts.** `block_a_metrics.py` (metric functions), `test_block_a_metrics.py` (must print
ALL PASS before scoring), `eval_block_a.py` (per-patch outputs, refuses to overwrite a test
result unless `FORCE=1`), `analyse_block_a.py` (numpy only, tables and intervals),
`check_data_integrity.py` (GeoTIFF headers and a pixel sample).

**Frozen choices.**
- Per-band range = training p1-p99 (`saturation_train_25697.json`); used for PSNR-range,
  SSIM-range and GMSD scaling. LPIPS (AlexNet) on B4/B3/B2 with the training p2-p98 stretch.
- SSIM: 11-tap Gaussian, sigma 1.5, K1 0.01, K2 0.03, valid region, in DN; L = 10000 DN
  (as before) and L = per-band range. The contrast-structure term is reported separately.
- PSNR with MAX = 10000 DN and MAX = per-band range. GMSD (Xue et al. 2014): 8-bit scaling
  by per-band range, 2x2 average downsampling, Prewitt, c = 170. SAM over 13 bands in DN.
- Spectra on the four native 10 m bands: mean removed, 2D Hann window, 16 log-spaced rings
  between wavelengths 20 m and 2,560 m. Pooled per ring: power ratio sum P_ff / sum P_rr;
  **real coherency** R = sum Re P_fr / sqrt(sum P_ff sum P_rr) (location-sensitive; primary);
  gain beta = sum Re P_fr / sum P_rr; aligned share R^2; unaligned power
  sum P_ff / sum P_rr - beta^2. Magnitude-squared coherence only as a registration
  diagnostic (a consistent shift keeps it high while R drops). Summaries over the rings
  inside the band-pass passband, 92-476 m.
- Shuffled SAR: each patch gets the SAR of a patch from another scene of the same season.
  A conditioning diagnostic: a chance level for correlation metrics only.
- Shift test: band-pass correlation of prediction vs target at integer shifts -3..+3 px along
  x and y (interior). Data level: correlation of the gradient magnitude of sigma-2-smoothed
  VV and VH against B8 at the same shifts.
- Median-index baseline: per-season median NDVI and NDWI of valid training pixels, sampled
  exactly as `baselines.py` (every 4th training patch, 1,000 px, seed 42).
- Strata: terciles of VV band-pass std (per split), dominant ground-truth cover class, season.
- Uncertainty: seed t-interval (n = 3), patch bootstrap and scene-cluster bootstrap (2,000
  resamples, seed 12345). The scene-level interval is the one used in text.

**Readings.**
1. Sanity first: Block A must reproduce L1, `bp_corr_10m`, NDVI and NDWI MAE of every
   `kid_indices*.json` to 1e-4 relative. If not, nothing else is read.
2. Metric table: for each metric, which arm it favours and whether the scene interval of the
   paired difference excludes zero. Descriptive; the registered primary stays the verdict.
3. Structure claims ("the GAN adds structure that does not line up") are made only for rings
   where the scene interval of the A3-g3 - L1-only difference excludes zero.
4. A paired metric whose shuffled-SAR score lies within 10% of the model's score is reported
   as insensitive to location.
5. Shift test: if the prediction-target correlation peaks away from zero shift in every arm,
   misregistration is reported as a factor; the data-level alignment is descriptive.
6. Index skill is reported against both baselines; the median-index constant is used in text.

**Deferred to a later Block A round**, registered separately before it is computed: a
13-band feature distance (SSL4EO-S12 weights) validated by one-band perturbations. It needs
a weights download that cannot be checked from here.

### Amendment, 2026-12-05 (fifth): Block A results

Scored as registered in the fourth amendment; descriptive. Reports: `reports/block_a_analysis.txt`,
`check_data_integrity.txt`, `finals_panels/`. Two decisions below were made after seeing the
results and are labelled post-hoc.

1. **Sanity:** all 18 run-split pairs reproduce `kid_indices*.json` (worst 7.8e-6 relative);
   `test_block_a_metrics.py` ALL PASS on the remote.
2. **Data integrity:** S1/S2 CRS, transform and shape identical in all 32,000 pairs; no NaN or
   nodata; DN > 10000 at most 0.014% of pixels; VV below -25 dB (clipped to the floor) 0.75% /
   2.09% / 0.14% of train / val / test pixels. **Three test scenes share ground with training
   scenes of another season:** `ROIs1158_spring_123` ~ train `ROIs2017_winter_144` (29 patch
   pairs, max overlap 0.93), `ROIs1970_fall_116` ~ `ROIs1158_spring_132` (133, 0.82),
   `ROIs2017_winter_81` ~ `ROIs1970_fall_64` (6, 0.53); 361 test patches (11%) lie in them.
   Val is geographically disjoint from train and test; seven train-train pairs also overlap.
   *Post-hoc sensitivity* (per-scene sums): without the three scenes the primary difference is
   unchanged (-0.0522 vs -0.0525, scene CI [-0.071, -0.032]); L1-only test L1 skill goes from
   +0.022 [-0.093, +0.153] to -0.006 [-0.146, +0.111]. The three scenes average +0.28 skill
   (+0.47, -0.07, +0.17), so leakage and scene difficulty cannot be separated. The split is
   described as scene-disjoint with 27 of 30 test scenes geographically disjoint, and any new
   split or CV fold must keep geographically overlapping scenes together.
3. **Metrics** (reading 2), A3-g3 vs L1-only, scene interval excluding zero on both splits:
   L1-only is favoured by L1, RMSE, PSNR, all three SSIM forms, SAM, band-pass and high-pass
   correlation, and NDVI MAE over land; A3-g3 by LPIPS (-7% val, -10% test) and NDWI MAE over
   water (-12%, -4.5%), and by KID on its seed interval. GMSD favours neither. PSNR differs by
   -0.88 dB with either MAX: MAX moves the level (31 vs 20 dB), not the comparison. Pooled NDVI /
   NDWI MAE differences are borderline (val NDVI [+0.000, +0.011], val NDWI [-0.000, +0.011],
   test NDVI [-0.002, +0.007], test NDWI [+0.001, +0.007]).
4. **Uncertainty:** scene intervals are 8-9.5x wider than patch intervals for the absolute
   level and 2.5-6.7x for paired differences; the primary still excludes zero at scene level.
5. **Shuffled SAR** (reading 4): band-pass and high-pass correlation fall to 0.000 +- 0.001.
   Insensitive to location by the 10% rule: the SSIM contrast-structure term at L = 10000 (test
   0.889 for the right SAR vs 0.879 for another scene's), SSIM at L = 10000 and PSNR at
   MAX = 10000 (test). The range-scaled forms are sensitive. Biases are identical under
   shuffling: they are a property of the output distribution, not of location.
6. **Spectra** (reading 3): L1-only real coherency falls from 0.51 / 0.41 (val / test, 2.2 km)
   to 0.12 / 0.13 at 106 m and about 0 below 30 m, and L1-only carries 9-10% of the target's
   92-476 m power. A3-g3 - L1-only: R does not differ at 357 m and above, is lower from 263 m to
   32 m (-0.03 to -0.056, scene CI excludes 0 on both splits); unaligned power is higher at every
   scale (passband +0.44 val, +0.38 test, CI excludes 0). Passband pooled, L1-only vs A3-g3 (val):
   power ratio 0.095 vs 0.55, R 0.24 vs 0.19, gain beta 0.074 vs 0.139, aligned share 0.057 vs
   0.035, unaligned 0.090 vs 0.53. MSC is close to R^2, so no consistent shift is hidden. The
   beta interval was added to `analyse_block_a.py` afterwards (registered estimator; analysis-
   only re-run, all other lines identical): A3-g3 - L1-only beta +0.066 [+0.045, +0.089] val,
   +0.049 [+0.022, +0.088] test. So the adversarial term adds correctly placed mid-scale
   structure (gain x1.9 val, x1.8 test) and adds structure that does not line up about 5-6x
   (unaligned power 0.090 -> 0.53 val, 0.086 -> 0.46 test). The withdrawn decomposition's
   direction and rough size (+97% correct amplitude) survive with a valid pooled estimator.
7. **Shift test** (reading 5): peak at zero shift for every arm on both splits; data-level
   SAR-B8 edge alignment peaks at 0 (val x at -1 by a 0.002 margin). No misregistration signal
   of 1 px or more.
8. **Baselines** (reading 6): the median-index constant is *worse* than indices of the
   per-season median bands overall (NDVI MAE 0.250 vs 0.233 val, 0.243 vs 0.218 test; better
   only for NDWI over water). It is the best constant for the training pixels, but val and test
   are greener. The implication drawn in correction 8 (index skill overstated) did not hold.
   *Post-hoc:* the text uses the lower skill of the two, i.e. the median-band baseline: NDVI
   +0.43 val / +0.22 test, NDWI +0.39 / +0.27, all scene intervals above zero. L1 skill vs the
   per-season median: val +0.215 [+0.104, +0.335], test +0.022 [-0.093, +0.153].
9. **Strata:** A3-g3's band-pass amplitude relative to the target is largest where the SAR has
   least structure (lowest VV tercile 2.11 vs 1.11 for L1-only, val) and over water (5.14 vs
   2.88). The correlation deficit holds in every stratum on test; on val the intervals include
   zero for the high-structure tercile, water, bare-urban and winter.
10. **Qualitative** (`finals_panels/`, evenly spaced patches, seed 42): L1-only is grey and
    blurred; A3 and A3-g3 are sharp, with realistic colour and texture that mostly does not
    follow the target. All arms reproduce strong SAR objects (water bodies, large blocks); none
    reproduces field boundaries even where the SAR shows parcels (val #1344, #2240). Val #3137
    (snow-covered relief, dark SAR): A3-g3 paints dark water, L1 0.270 vs 0.070 for L1-only.
    Snow scene `ROIs1158_spring_26`: every arm paints a snow-free landscape with the SAR's lake
    outlines.

### Amendment, 2026-12-19: protocol moves to `reframed_paper_plan.md`

From this date the working protocol for all new experiments is `reframed_paper_plan.md` in the
repository root: grouped five-fold geographic cross-validation, L1-only vs A3-g3 with three seeds,
the baseline ladder, a five-run discriminator-LR check and a frozen SEN12TP evaluation. Changes
to that protocol are recorded in its own change log, not here.

Everything above in this file stays as written and is the exploratory record of the study (arm
study, finals, 10-band ablation, Block A). The audit of 2026-12-19 (`audit_report_2026-12-19.md`)
lists the corrections to its interpretations; the registered finals verdict is not revisited.

## Early abort

`D_out_fake` < 0.02 at epoch 15 means the arm has failed; the run stops there. An
aborted arm has no epochs 16-20, so S1, S2, S3, T, F and C are recorded as FAIL.

## A_base reproduction check

A_base must reproduce the reference run (`trained_baseline_scenesplit_sn`):

- epoch 1: max abs diff < 1e-3 on `train_G_L1_raw`, `train_D_out_fake`, `train_G_GAN`
- epochs 1-20: `D_out_fake` < 0.05 reached within +/-2 epochs of the reference, and
  epoch-20 values within roughly 10% relative

If it fails, report the library version delta and continue with the new A_base as the
reference, provided it still collapses qualitatively.
