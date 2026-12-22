# Team 26 | What Is Missing from Synthetic Night?

Qisheng Zhou and Baosheng Jin, NYU Computer Vision, Fall 2026

This package extends the team's snapshot of revision 1a59d17 with the report scripts, a compact export of the original Torch results, the pipeline folder and expected outputs. The offline check runs on a CPU without credentials or a connection to NYU Torch.

## Rebuild the paper

Use Python 3.11 or newer. The tested environment used Python 3.12 and NumPy 2.3.5. Run these commands from the folder containing this file.

~~~sh
python3 -m pip install -r requirements.txt
python3 pipeline/rebuild_all.py
~~~

The rebuild first recovers the rank and training tables from the saved JSON data. It checks their agreement with the report inputs, regenerates the figures' plot data and confirms the 12 expected outputs. The command writes only derived files in recomputed/. See [the pipeline guide](pipeline/README.md) for the inputs, independent descriptor scoring, the 190 training commands, additional dependencies and limitations.

## Run the individual analysis steps

To start directly from the CSV files, the following scripts are also available.

~~~sh
python3 analysis/presentation_results.py
python3 reproduce.py
python3 plot_data.py
~~~

The last two scripts create or replace derived files only in the local recomputed directory. Do not use Python's optimization switch, as it removes assertions. Compare the generated files with the expected directory. The original inputs remain unchanged. Minor last-digit floating point differences across builds need not change the rounded values.

| Report item | Output in recomputed | What the script does |
| --- | --- | --- |
| Table 1 | coverage.csv | Checks retained pairs, recording counts and median offsets. Official totals come from the site audit. |
| Table 2 | query.csv | Recovers exact hit counts per recording for real and day, scores the synthetic ranks, and runs paired bootstrap comparisons. |
| Figures 1 and 2 | examples.csv | Verifies the hashes of the example photographs and checks synthetic ranks. The figures use case 03 and case 02 in results/case_images. |
| Viewpoint analysis | viewpoint.csv | Computes differences between existing binned recalls. The intervals for these contrasts come from the archived bootstrap summary. |
| Table 3 | camera.csv | Computes all four exposure, noise and blur sequences from one-based ranks. |
| Figure 3 | strength.csv, sweeps.tex | Recalculates clean and perturbed results from 36,344 ranks. Each baseline matches the extraction method used in its sweep. |
| Table 4 | training.csv | Averages the 15 site and seed results for each main condition and the day-only control. |
| Figure 4 | site_gains.csv, sites.tex | Compares paired runs before and after camera processing by held-out site. |
| Sensitivity check | sensitivity.csv | Recomputes the five-site mean difference after excluding one site from the average. No retraining takes place. |
| Table 5 | matched_seeds.csv | Uses seeds 0 and 1 at every site for all training sources. |

The plot script produces the two TikZ files included in the LaTeX project. To rebuild the plots, copy both .tex files from recomputed to the figures folder in that project. Case images are unchanged copies of the photographs in results/case_images. The hash fields in case_manifest.csv refer to the full-resolution originals. The separate display_hashes.json covers the rotated and resized JPEGs used in the figures. Captions and table displays are typeset in main.tex.

## Inputs and boundaries

The fixed-retrieval script joins synthetic ranks to the shared-gallery sample by pair ID. The real-night and unedited day comparisons use integer hit totals per recording recovered from baseline_metrics.csv. That is sufficient for the paired cluster bootstrap because the sampling unit is a complete recording. The script verifies the original three intervals against paired_deltas.csv and computes the two additional generator intervals from the same recording-level sampling weights. Differences use unrounded values.

The repository's real-night scores for fine-tuning are in results/tables/finetune_site_seeds.csv. The accompanying run_metadata.json contains selected configuration fields and night metrics from the team's original result exports. This is a cross-check of the export of the same 190 runs, not an independent repetition. These cover 135 main runs, 15 day-only controls and 40 supplemental Aria runs. The subset with two seeds reuses the corresponding controls. No run is counted twice in any mean.

The package reproduces the report from stored evaluation outputs. It does not contain the raw Oxford dataset, model weights or complete code for generating images and training MegaLoc. The older pipeline files in code and analysis document the methods and may require additional files and machine-learning dependencies. They are not run by the three commands above. The original proposal describes additional experiments beyond this report.
