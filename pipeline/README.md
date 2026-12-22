# Rebuilding the experiments

## Offline verification

From the archive root, run `python3 pipeline/rebuild_all.py` with Python 3.11+ and NumPy. This recreates the files in `recomputed/from_runs/`, runs the paper analysis on them in a temporary directory, and verifies all ten CSVs and two TikZ files against `expected/`. CSV comparisons allow rounding differences. The plot files must match exactly. The original inputs stay in place.

The compact `report_runs.json.gz` contains selected fields from the team's December 9 Torch export. The five E1 files provide zero-based source-session-excluded ranks for 2,860 proposed pairs. The 190 E2 records provide the training settings and held-out real-night scores for the paper. Large arrays, unrelated trials, server logs, and model weights are excluded.

* `export_runs.py` matches query and source IDs against the B2 eligibility table. It checks that every retained pair has a positive for both poses and no additional duplicate removal. It then converts ranks to one-based positions and rebuilds the 16 columns for four generators and four camera settings.
* `check_gallery.py` reproduces the day and synthetic recalls for every group in the B2 and B3 tables. The offline route retains the 62 real-night baseline and 36 real-night viewpoint rows from the matched evaluation. The original E1 real-night scores allow a different set of candidates and cannot substitute for B2.
* The exposure, noise and blur sequence in Table 3 uses the E1 ranks. The independent sweeps in Figure 3 start from separate clean extractions. Their 36,344 ranks come from `results/strength_results/per_query_ranks.csv.gz`. The real-night viewpoint intervals use the original bootstrap output.
* `finetune_grid.py` lists 190 commands drawn from the selected run settings. They cover 135 main results, 15 day controls and 40 Aria results. The script launches no training by default.

## Import from a completed workspace

Start from a copy of the project. The importer expects the same five sites and sample as the paper. It reads `outputs/e1/SITE/e1.json`, `outputs/e2/SITE/ARM/seedN/result.json`, `outputs/b2/per_query.csv` and `outputs/b2/pair_eligibility.csv`. A different B2 folder can be passed with `--b2` and `--pairs`. Never supply E1 full-gallery real ranks. Use a separate output directory.

~~~sh
python3 pipeline/export_runs.py --runs /path/to/project/outputs --out recomputed/new_runs
python3 pipeline/finetune_grid.py --site bodleian-library --arm qwen_imgimg --seed 0
~~~

Add `--verify` to the first command for a strict comparison against the paper inputs. With `--runs`, all real-night recalls in those two tables are recomputed from the B2 per-query file. Fresh scores can differ after re-extraction or retraining. Do not mix them with the paper's stored confidence intervals.

## Re-score cached descriptors

This optional CPU path requires NumPy and h5py. It reads original images for duplicate checks, along with poses, lists, twin assignments and HDF5 files. It does not need the generator, a model checkpoint or an HLOC installation. Run the small generated-data test before using a complete cache.

~~~sh
python3 -m pip install h5py
python3 pipeline/test_cached.py
python3 pipeline/rescore_features.py --root /path/to/project --out recomputed/matched
~~~

The root must contain `data/odn/aria/`, `outputs/twins/SITE.json` and `outputs/e1/SITE/gfeat-TAG.h5`. Tags include db, real, day, the four generators with each camera setting, and blur-only variants of CycleGAN and InstructPix2Pix. The scorer repeats B2 with all 20 conditions. It excludes the source recording and cross-recording duplicates, evaluates each pose separately and saves top-ten IDs, per-query ranks and recording-level bootstrap comparisons. A new output folder is required. Its stable sort can resolve exact ties differently from the original E1 probe. Use the offline command to recover the published rankings exactly.

## Image and training stages

The commands below describe the archived workflow. They require additional source files, inputs and environments from the original workspace. Use a separate copy for any regeneration. E1 writes its scene JSON and reuses existing descriptor caches. Old caches can mix experiments.

1. Put the Oxford data under `data/odn/aria/` and run `python3 code/build_twins.py` with SciPy and NumPy. The original scene lists include qtwins, traintwins and calib. Pose pairing alone does not produce all three lists.
2. Production used `code/gen_night.py` for CycleGAN, InstructPix2Pix, CycleGAN-Turbo and Qwen. The project's December 8 notes identify the Qwen run as Diffusers, 768 pixels, BF16 and 40 steps. The included `code/qwen_vllm_client.py` was a throughput trial. Use the production generator to reproduce that experiment.
3. Regenerate camera parameters with `code/calib_fit.py` and IMU vectors with `code/imu_blur.py`, or supply the complete original `outputs/imaging_params.json` and `outputs/imu_blur/`. The earlier parameters in `results/tables/` cover day, CycleGAN, InstructPix2Pix and Turbo only.
4. With the project's MegaLoc-enabled HLOC, weights, images and calibration available, run `python3 code/e1_probe.py --scene SITE --gens cyclegan ip2p turbo qwen` once for each site. Use `--variants_only` beforehand to prepare the camera variants separately. Then run the matched scorer above. For the original B2 and B3 outputs use the commands below from a project copy with no existing b2 or b3 outputs.
5. For Aria, train CycleGAN-Turbo on the four training sites of each fold with `code/train_turbo_odn.py --test_site SITE --tag aria`. The second variant uses `--tag ariab --steps 10000 --lambda_gan 2 --lambda_cycle_lpips 2 --lambda_idt 0.2`. Generate and calibrate each fold separately before fine-tuning. The held-out site must stay outside the generator training set.
6. Inspect the commands with `python3 pipeline/finetune_grid.py`. To execute a selected condition, add `--root /path/to/isolated/copy --run` to the filtered example above. The copy needs the original `code/train_megaloc.py`, model files, complete data and GPU environment. The launcher checks saved metadata before skipping an existing result.

~~~sh
python3 analysis/evaluate_b2.py --out outputs/b2
python3 analysis/check_results.py outputs/b2
python3 analysis/evaluate_b3.py --out outputs/b3
for i in 0 1 2 3 4
do
    python3 analysis/strength/sweep_v2.py "$i"
done
python3 analysis/strength/summarize.py
~~~

The sweep uses CUDA, PyTorch, torchvision, OpenCV, safetensors, the MegaLoc checkpoint at `weights/model.safetensors` and the project caches. The plotting scripts also use Matplotlib. Those stages were not retrained or rerun for this archive. The generator, calibration and training entry points named above are missing from this snapshot. The supplied `requirements.txt` covers the offline report only.
