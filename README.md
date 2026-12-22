# What is missing from synthetic night?

**Team 26, SessionFusion**  
[Qisheng Zhou](https://github.com/Jaasssoooonnnnn) and [Baosheng Jin](https://github.com/Eric-Jinbaosheng), NYU Computer Vision, Fall 2026

Can a model trained with night views generated from daytime photos recognize a location after dark? We studied five Oxford Day-and-Night sites using MegaLoc. We measured how easily the model matched each type of query and how each type of training data affected retrieval at a new site.

## Reproduce the final report

From the repository root, use Python 3.11 or later in a fresh environment. The offline check needs only NumPy and the files in this repository.

```sh
python3 -m pip install -r requirements.txt
python3 pipeline/rebuild_all.py
```

The script uses saved rankings and experiment records to check 2,596 matched queries, 36,344 perturbation ranks and 190 fine-tuning runs. It verifies 10 CSVs and two LaTeX plot files against [the expected outputs](expected/) and writes new files to `recomputed/`.

The two commands printed in the report also work from this directory. See [the replication guide](REPLICATE.md) for the inputs to each figure and table, and [the pipeline guide](pipeline/README.md) for scoring from cached features and inspecting the training grid. Training from scratch needs additional scripts, Oxford data, calibration files and weights.

## Reproduce the presentation results

From the repository root, run the following command with Python 3.11 or newer. It uses the standard library and the archived CSVs.

```sh
python3 analysis/presentation_results.py
```

The script checks the matched sample and the full set of 135 site, seed and training-condition combinations used in the [three-slide presentation](docs/Team_26.pptx).

### Fixed-model retrieval

For each real night query, we selected a daytime source with a similar camera pose. All query variants searched the same daytime gallery after excluding that source recording and identical copies. A first result counted as correct within 5 m and 30 degrees of the relevant camera pose. We retained the 2,596 pairs with a valid match for both poses.

| Night query | Recall@1 |
| --- | ---: |
| Real | 37.60% |
| CycleGAN | 49.00% |
| Qwen-Image-2.1 | 69.80% |
| CycleGAN-Turbo | 74.11% |
| InstructPix2Pix | 79.58% |

For Qwen, cumulative exposure, noise and motion blur reduced recall from 69.80% to 58.09%. The largest step was the addition of noise, a drop of 6.32 percentage points. The [independent strength sweep](results/strength_results/report.md) varies one factor at a time for CycleGAN and InstructPix2Pix.

### Training for retrieval at a new site

We held out one site at a time, fine-tuned on the other four and tested on real night photos. These figures average all five held-out sites and three seeds equally. Training on real nights reached 54.89%.

| Synthetic training images | Original | With camera effects | Gain in percentage points |
| --- | ---: | ---: | ---: |
| CycleGAN | 48.28% | 52.25% | 3.97 |
| CycleGAN-Turbo | 49.18% | 52.05% | 2.87 |
| InstructPix2Pix | 44.61% | 46.20% | 1.59 |
| Qwen-Image-2.1 | 44.16% | 48.55% | 4.39 |

The gap to the best synthetic result fell from 5.71 points for original Turbo to 2.64 points for CycleGAN with camera effects. InstructPix2Pix produced the easiest queries, while CycleGAN with camera effects gave the highest mean recall among the synthetic training conditions. The [Aria comparison](results/aria/report.md) uses two matched seeds.

## Project files

- [Research proposal](docs/proposal.md) describes the original hypotheses.
- [Source scripts](code/) cover camera poses, day and night pairing, image transformations, the Qwen client, feature extraction and reporting.
- [Analysis](analysis/) includes matched-gallery scoring, paired comparisons, viewpoint groups, strength sweeps, case selection and fine-tuning summaries.
- [Data audit](results/audit/report.md) and [retrieval cases](results/figures/) document the sample and individual successes and failures.
- [Results tables](results/tables/) include pair eligibility, one-based synthetic ranks, the real-night baseline and held-out site and seed results.

The full image pipeline requires Oxford Day-and-Night data under `data/odn/aria`, precomputed features, generated images, calibration files and model weights. The local archive covers evaluation and selected generation scripts. The original general generator, MegaLoc training entry point and full cluster environment still need to be recovered. The scripts use repository-relative paths. The raw dataset, model weights and cluster caches are kept outside Git.

## Project timeline

The following 20 commits were reconstructed from team records.

| Batch | Date | Author | Topic |
| ---: | --- | --- | --- |
| 01 | 2026-11-02 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Recover the research proposal and project scope |
| 02 | 2026-11-04 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Load Oxford image lists and camera poses |
| 03 | 2026-11-06 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Pair night queries with nearby daytime views |
| 04 | 2026-11-08 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Include the MegaLoc model used for retrieval |
| 05 | 2026-11-10 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Model exposure, sensor noise and motion blur |
| 06 | 2026-11-12 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Extract descriptors and rank daytime images |
| 07 | 2026-11-14 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Summarize retrieval conditions across sites |
| 08 | 2026-11-16 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Evaluate matched queries against a shared gallery |
| 09 | 2026-11-18 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Check positive ranks and gallery exclusions |
| 10 | 2026-11-20 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Compare imaging effects and viewpoint groups |
| 11 | 2026-11-22 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Prepare repeatable noise and blur perturbations |
| 12 | 2026-11-24 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Evaluate image strength settings with MegaLoc |
| 13 | 2026-11-26 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Aggregate strength sweeps and paired intervals |
| 14 | 2026-11-28 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Summarize held-out sites and training seeds |
| 15 | 2026-11-30 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Select representative successes and failures |
| 16 | 2026-12-02 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Compare fine-tuning runs and the matched Aria subset |
| 17 | 2026-12-04 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Audit source coverage and calibrated camera settings |
| 18 | 2026-12-06 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Import Oxford evaluation tables, plots and case studies |
| 19 | 2026-12-08 | <a href="https://github.com/Jaasssoooonnnnn"><img src="https://avatars.githubusercontent.com/u/176039635?v=4&amp;s=48" alt="Qisheng Zhou" width="24" height="24"></a> [Qisheng Zhou](https://github.com/Jaasssoooonnnnn) | Recover the Qwen image-editing client |
| 20 | 2026-12-10 | <a href="https://github.com/Eric-Jinbaosheng"><img src="https://avatars.githubusercontent.com/u/184507527?v=4&amp;s=48" alt="Baosheng Jin" width="24" height="24"></a> [Baosheng Jin](https://github.com/Eric-Jinbaosheng) | Compare four generators and archive the class presentation |
