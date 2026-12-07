# Noise and motion-blur intensity on matched Oxford retrieval

Both synthetic generators use the same 2,596 eligible queries, daytime gallery and actual twin-pose positives as B2. The six interventions start from each decoded synthetic image. The noise sweep varies only the standard deviation of signal-dependent noise. The blur sweep varies only motion-kernel length, with a fixed source-specific direction. Both hold exposure at 1 and add no JPEG round trip. Zero is the recomputed clean control. These independent interventions use different backgrounds from the earlier calibrated exposure/noise ablations. The real-night line uses B2 cached results.

All charts show pooled Recall@1. The CSV also gives Recall@5 and Recall@10 by site and overall. Uncertainty in the difference from zero uses 10,000 paired bootstrap draws of night recordings within sites.

| Factor | Strength | CycleGAN R@1 | InstructPix2Pix R@1 |
|---|---:|---:|---:|
| Clean | 0 | 48.92% | 79.58% |
| noise | 0.5 | 49.00% | 79.20% |
| noise | 1 | 49.15% | 78.12% |
| noise | 2 | 47.69% | 74.92% |
| blur | 4 | 48.07% | 79.39% |
| blur | 8 | 42.76% | 76.93% |
| blur | 16 | 35.71% | 70.88% |

Real night R@1 = 37.60%. Noise settings multiply the calibrated noise standard deviation by 0.5, 1 and 2 at the input brightness. Blur lengths are 4, 8 and 16 pixels at the 1,408-pixel reference height. These are simulated strength settings. Camera motion directions were not measured for this sweep.

Across both generators and all sites, 3 of 5,192 clean query/generator combinations differed from B2 on any Recall@1/5/10 hit indicator when re-extracted. Minimum cosine similarity with the reference clean descriptors was 0.999985. See clean_validation.csv and the original clean metrics in B2 job 25836838. The same extraction settings were used for clean and modified images.

The per-query file contains one rank for each clean or perturbed condition and generator (36,344 rows). Config lists the noise parameters, seed convention and input hashes. The A-side package includes ten actual medium-strength five-image panels, site and recording quality statistics, and image-level verification.

## Compute and replication

The sweep used 5,106 distinct source/generator combinations (288 on CPU and 4,818 on GPU). Both paths use the same FP32 model, input processing and evaluator. Each source is checked against its B2 clean descriptor. CPU blocks let GPU jobs resume already-completed inputs. See config.json for input and code hashes and clean_validation.csv for the checks and Slurm job IDs. All 36,344 stored ranks were re-aggregated independently and matched every synthetic Recall cell.
