# Experiment record

This summary uses the surviving project notes, evaluation exports and presentation. The team dates the start of the project to November 2, 2026. The available material does not identify the exact contents of individual November updates.

| Date in 2026 | Evidence |
| --- | --- |
| December 4 | Project notes record five Oxford sites, day and night pose pairing, camera calibration, and CycleGAN and InstructPix2Pix generation. |
| December 5 | The project log describes the first retrieval probe, viewpoint controls and held-out-site training. The original probe used a different candidate set from the final matched comparison. |
| December 6 | The [matched evaluation](../results/tables/baseline_metrics.csv) retained 2,596 of 2,860 candidate pairs. Jobs 25836838 and 25837226 supplied the shared-gallery baseline and [factor comparisons](../results/tables/factor_contrasts.csv). The [data audit](../results/audit/report.md), [strength sweep](../results/strength_results/report.md) and [Aria results](../results/aria/report.md) document separate protocols. |
| December 8–9 | The Qwen extension added a fourth generator. The December 9 export supplies the per-condition rankings and [training outcomes](../results/tables/finetune_site_seeds.csv). |
| December 10 | The [class presentation](Team_26.pptx) compares four generators and real night data on matched queries and held-out sites. |

## Reading the archived files

The matched evaluation uses separate positive sets for the real and source-day camera poses. Both variants share the same gallery. The table `synthetic_ranks.csv` records one-based ranks after source-session exclusion for the eligible pair IDs. The real baseline comes from the matched evaluation. The unfiltered probe uses a different real gallery.

In the training export, the suffix `_imgimg` denotes the calibrated imaging condition. The presentation includes real training and four synthetic methods with and without camera effects. Each condition has five sites and three seeds. The additional daytime and two-seed Aria rows are available for separate comparisons.

Historical run hashes describe the original files on the cluster. The repository copies use portable paths, so their file hashes may differ from those in the run manifests.
