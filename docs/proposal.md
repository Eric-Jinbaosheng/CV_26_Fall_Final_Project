# Research Proposal: What Is Missing from Synthetic Night?

Decomposing the real–synthetic gap in night-time visual localization

## Research question

When localization models are trained for night, what do real night images contain that synthetic ones lack, and which of those differences actually matter?

We compare real and synthetic night at matched coverage, then split the gap into five candidate factors:

| Factor | Real night has, synthetic lacks | Should the effect transfer to other cameras? |
| --- | --- | --- |
| Coverage | Nothing: synthetic can cover every day frame, real only recorded routes | Yes |
| Imaging | Low-light sensor noise, motion blur, the camera's exposure and tone curve | No, it is camera-specific |
| Viewpoint | Real pairs differ in viewpoint; a synthetic image is pixel-aligned with its own day source | Yes |
| Scene change | Real night and day were often recorded on different dates | Yes |
| Illumination structure | Point lights, lit windows, night shadows | Yes |

## Motivation

- **Night localization still fails at retrieval.** On Oxford Day-and-Night (ODN), RoMa with MegaLoc places 70% of Bodleian and 32% of Keble night queries within (0.25 m, 2°). With ground-truth retrieval these rise to 81% and 42%.
- **The standard fix is synthetic night**, as in NocPlace, Ret4Loc and Dark Side Augmentation (DSA, ICCV 2023). DSA found GAN-made night beat real night for retrieval training.
- **That comparison mixed realism with diversity.** The synthetic set came from about 98k images, the real set from a small number of lit landmark photos. DSA itself credits diversity.
- **Prior work isolates single factors only.** Noise: DarkFeat, and Dark3R, where captured noise beats simulated noise. Blur: Blurry Places (RA-L 2025). Simulator parts for night segmentation: SOLO. None compares real and synthetic night from the same scenes or splits the gap between them.
- **ODN allows a controlled test.** Real night frames and the day frames we turn into synthetic night share one Aria camera, five sites and one pose frame per site.
- **The answer outlives any generator.** It tells generator and augmentation designers what to fix, not which model won.

## Method

1. **Matched sets.** For each real night frame, take its nearest day frame by pose (its twin). The synthetic set is the twins passed through a generator, so both sets share places, counts and near-identical viewpoints.
2. **Three generators**, so the result is not tied to one: InstructPix2Pix, a current instruction-based image editor, and a CycleGAN trained on Aria day and night frames.
3. **Factor interventions in both directions**, adding each factor to synthetic and removing it from real:
   - Imaging: add calibrated noise and blur from the recorded 1 kHz head motion, versus denoising real frames and keeping only low-blur ones.
   - Viewpoint: pair synthetic images only with day frames from other viewpoints.
   - Scene change: pair with day frames from other dates, versus same-evening real pairs only.
   - Illumination structure: mask light sources in real night, with an area-matched random mask as control.
   - Coverage: scale synthetic up to all day frames.
4. **Models.** Fine-tune MegaLoc (last 4 DINOv2 blocks plus the SALAD aggregator) with multi-similarity loss, mixing in GSV-Cities to keep day performance. Replicate the main arms on the ALIKED + LightGlue matcher.

## Experiments

Training uses leave-one-site-out splits on ODN. Testing uses the held-out site's official day database and night queries, plus external night benchmarks.

| # | Experiment | Purpose |
| --- | --- | --- |
| E0 | Reproduce hloc with ALIKED + LightGlue and MegaLoc top-50 | Must match ImLoc's published night average (57.6 / 65.5 / 69.8) within 2 points |
| E1 | Off-the-shelf models on real night, synthetic night, and synthetic plus each factor | Shows which factor makes synthetic as hard as real, with no training |
| E2 | Day-only vs real vs synthetic (3 generators), 5 folds × 3 seeds | **Go/no-go:** real must beat synthetic by at least 3 points of Recall@1 |
| E3 | One arm per factor, in both directions | Each factor's share of the gap |
| E4 | Full localization on ODN; transfer to Tokyo 24/7, SVOX, SF-XL night, Aachen and RobotCar night | Do retrieval gains survive the pipeline? Does imaging fail to transfer, as predicted? |
| E5 | Repeat the main arms on LightGlue | Do local features depend on different factors? |

Metrics: Recall@1/5/10 for retrieval; for localization, the share of night queries within (0.25 m, 2°), (0.5 m, 5°) and (1 m, 10°), with 95% intervals bootstrapped over recordings.

Compute: about 330 H100-hours, or 225 without E5. Every job fits on one GPU.
