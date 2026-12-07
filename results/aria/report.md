# Aria and B4 matched comparison

All five Aria fold logs ended with done on 6 December 2026. The final fold finished at 18:39:03 EST (Oxford Robotics Institute). At 19:31 EST the five enclosing Slurm allocations still showed RUNNING. This comparison used existing results only.

The 20 Aria results and 50 B4 results in matched_inputs.tar.gz cover the same five held-out Oxford sites, seeds 0 and 1, and seven MegaLoc training groups. All 50 baseline files match the source SHA-256 digests in the original B4 finetune_metrics.csv. Each of the ten site/seed pairs has equal weight per group. Recall measures real night queries against the daytime gallery. Each model used 1,500 iterations, P=32, K=4, resolution 322, learning rate 0.00001 and four fine-tuned backbone blocks.

| Training images | R@1 (%) | R@5 (%) | R@10 (%) |
|---|---:|---:|---:|
| Real night | 55.13 | 72.30 | 77.64 |
| CycleGAN-Turbo | 49.01 | 65.79 | 71.03 |
| CycleGAN | 48.17 | 64.78 | 70.61 |
| Aria + imaging degradation | 45.89 | 62.10 | 67.73 |
| InstructPix2Pix | 44.68 | 60.50 | 65.81 |
| Aria | 44.13 | 60.34 | 66.13 |
| Day-only | 42.71 | 59.16 | 64.25 |

## Site means for Recall@1

| Held-out site | Real night | CycleGAN-Turbo | Aria | Aria + imaging degradation |
|---|---:|---:|---:|---:|
| bodleian-library | 41.38% | 33.17% | 28.95% | 30.84% |
| hb-allen-centre | 69.62% | 61.03% | 52.56% | 56.41% |
| keble-college | 21.02% | 15.37% | 13.33% | 14.49% |
| observatory-quarter | 65.02% | 59.56% | 49.69% | 51.15% |
| oxford-robotics-institute | 78.60% | 75.91% | 76.12% | 76.57% |

Aria with imaging degradation gained 1.76 percentage points over plain Aria in mean night R@1. All five site averages increased. The imaging variant averaged 3.12 points below CycleGAN-Turbo and 9.23 below real-night training. The separate three-seed B4 slide reports a 5.71-point gap between real night and Turbo. The matched two-seed gap between those two groups is 6.12 points. All differences use unrounded means.

Input paths follow outputs/e2/<site>/<arm>/seed<seed>/result.json in the project. The calibrated preset applies to synthetic training images. See code/jobs/aria_fold.sh and code/train_megaloc.py. The associated Slurm allocations are 25842710 (Bodleian), 25842709 (HB Allen), 25747548 (Keble), 25831654 (Observatory) and 25769223 (Oxford Robotics). No job was submitted for this summary.
