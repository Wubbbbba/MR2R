# Mixed-Noise Recorrupted-to-Recorrupted: Self-Supervised Image Denoising via Mean Transfer

This repository provides the code and evaluation records for Mixed-Noise Recorrupted-to-Recorrupted (MR2R). It contains DnCNN-17 training sources, observation manifests, sequential batch normalization (BN) calibration, evaluation code and per-image measurements. The companion release asset is **MR2R-models-v1.0.0.zip**. Obtain the [DIV2K training and validation images](https://data.vision.ee.ethz.ch/cvl/DIV2K/) separately. No dataset download is triggered by these scripts.

For evaluation with the published weights, extract `MR2R-code.zip` and `MR2R-models-v1.0.0.zip` into the same parent directory. Run the commands below from `MR2R/`, with the model files in `../MR2R-models-v1.0.0/`.

## Figures

The editable source and compiled diagram for Figure 1 are in `results/figures/Figure_1_Source.zip`. The diagram shows one PG training pair and one prediction on a crop of DIV2K image 0803. The manuscript and supplementary source archives contain the published figures. The commands below regenerate the four quantitative plots from the recorded measurements.

## Reproducing the reported results

| Task | Entry point | Inference per image |
| --- | --- | --- |
| DIV2K mixed and single noise | evaluate.py | 30 matched draws per candidate, one pass for supervision |
| Noise2Self on DIV2K | `replay_masked.py` for published weights, `run.py train` for [training](#noise2self-training-on-div2k) | 25 disjoint masks |
| Kodak24 and CBSD68 | stage_external.py, then the external evaluation commands below | 30 draws per candidate, one pass for supervision |

## Noise2Self and external evaluation

### Noise2Self with published weights

For each observation, J denotes the number of predictions averaged by the proposed method. All reported mixed- and single-noise self-supervised candidates use J = 30. Each supervised reference uses a single pass. The main comparison uses the epoch-600 checkpoint for every model. Layerwise BN calibration uses training inputs only, with perturbed observations for the candidates, original noisy observations for supervision and masked observations for Noise2Self.

The release contains two model indexes. MODEL_INDEX.csv lists the 78 core networks. NOISE2SELF_INDEX.csv lists the six baselines. Use **calibrated.pt** with 25 disjoint masks for Noise2Self. Layerwise calibration used one masked crop per noisy training image. Each GROUP.json in noise2self/ reports masked_bn25 for the main comparison and original_masked25 for the BN statistics saved at epoch 600. Each pixel comes from its masked pass. The candidate models use 30 independent perturbations of a shared observation, followed by averaging and clipping. The 60 mixed-noise networks transfer unchanged to Kodak24 and CBSD68. See examples.csv for full-image metrics and crop origins for main Figures 2–4 and Supplementary Figures 4 and 5.

Run these checks before evaluation. The first two read stored measurements and source digests. The third also loads 12 Noise2Self snapshots on CPU.

~~~bash
python verify_comparisons.py
python verify_baselines.py
python verify_baselines.py --models ../MR2R-models-v1.0.0
~~~

For a full masked replay use Linux and one visible CUDA GPU with the PyTorch build recorded in noise2self/GROUP.json. Set VAL to the folder containing 0801.png through 0900.png. The script checks the regenerated observation hashes. Choose any group in NOISE2SELF_INDEX.csv and a fresh output path.

~~~bash
CUDA_VISIBLE_DEVICES=0 python replay_masked.py pg_quarter --models ../MR2R-models-v1.0.0 --images "$VAL" --output work/pg_quarter.json
~~~

For the paired original BN column in Supplementary Table 11, append --original-bn to the replay command and choose a different output file. Both variants use identical validation masks and noisy inputs. The default weights already include calibration. To reproduce calibration separately, set TRAIN to the directory of 0001.png through 0800.png and run the following command with a fresh output path.

~~~bash
CUDA_VISIBLE_DEVICES=0 python calibrate_masked.py pg_quarter --models ../MR2R-models-v1.0.0 --images "$TRAIN" --output work/pg_quarter_rebuilt.pt
~~~

The script checks the observation hashes, crop and masked-input digests and layerwise moments against noise2self/GROUP_bn.json. It keeps learned parameters fixed. Use the checkpoint from `calibrate_masked.py` to inspect the recomputed BN statistics. For evaluation, point `replay_masked.py --models` to the extracted model release. The replay script verifies the checkpoint hash and metadata against the release records. The scripts in `src/comparisons/inference/` document the Noise2Self comparisons of direct and masked inference with different BN statistics. The published crop locations and scores are in `examples.csv`.

### Noise2Self training on DIV2K

Training requires the source code and DIV2K images. The six runs use Linux, one NVIDIA A30 per run and PyTorch `2.4.0a0+f70bd71a48.nv24.06` (NVIDIA PyTorch 24.06). The 900 noisy images are held in host memory for one setting at a time (64 GiB host RAM recommended).

The dataset root contains `DIV2K_train_HR/0001.png` through `0800.png` and `DIV2K_valid_HR/0801.png` through `0900.png`. The alternative validation directory name is `validation_HR_full`.

~~~bash
export DIV2K=/data/DIV2K
export CUDA_VISIBLE_DEVICES=0
python -m pip install "numpy>=1.24,<2" "Pillow>=9"
python src/comparisons/noise2self_pg_gp/run.py train --data "$DIV2K" --groups pg_quarter pg_base gp_quarter gp_base
python src/comparisons/noise2self_gg/run.py train --data "$DIV2K" --groups gg_quarter gg_base
~~~

Each run checks the noisy observations and masked crops against the reference digests before training for 600 epochs. The `verify-data` action runs these checks alone. Layerwise BN calibration uses one masked 512 × 512 crop per training image. Evaluation uses the same 25 disjoint masks for the calibrated model and the original epoch-600 model on each full-resolution validation image.

Results for each setting are in `work/noise2self/<group>/`. A repeated command resumes training or evaluation. The `evaluate` action uses the local epoch-600 checkpoint.

| File | Contents |
| --- | --- |
| `checkpoint_e600.pt`, `history.json` | Trained model, optimizer state and epoch records |
| `masked_bn.pt`, `masked_bn.json` | Calibrated model and layerwise statistics |
| `masked_bn25.json` | Main comparison and calibrated BN column of Supplementary Table 11 |
| `original_masked25.json` | Original BN column of Supplementary Table 11 |

Both evaluation files contain per-image metrics in `rows` and averages in `mean`. The reported PSNR (dB) and SSIM are `projected_psnr` and `projected_ssim`. Each prediction is clipped to [0, 1] before the image metrics are computed.

### Kodak24 and CBSD68

The `external/` directory contains the fixed DIV2K selections, observation hashes and 5,520 per-image records. To rerun the evaluation, download the two archives below and keep the PNG files in their original encoding.

| Dataset | Archive | Expected contents |
| --- | --- | --- |
| Kodak24 | [Kodak lossless image suite](https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/archive/refs/heads/master.zip) | 24 files from `PhotoCD_PCD0992/01.png` to `24.png` |
| CBSD68 | [DeepInverse CBSD68](https://huggingface.co/datasets/deepinv/CBSD68/resolve/main/CBSD68.tar.gz) | 68 PNG files named `0000.png` through `0067.png` |

Set the following paths to the downloaded archives. The staging script copies them to a new working directory. `prepare_external.py` checks the Kodak PNG digests and the SHA-256 digest of the CBSD68 archive before generating observations. Use Linux with CUDA and enough space for the prediction files. Run the commands from the repository root.

~~~bash
export KODAK=/absolute/path/to/Kodak-Lossless-True-Color-Image-Suite-master.zip
export CBSD=/absolute/path/to/CBSD68.tar.gz
export CUDA_VISIBLE_DEVICES=0
python stage_external.py --models ../MR2R-models-v1.0.0 --kodak "$KODAK" --cbsd "$CBSD" --output work/transfer
cd work/transfer/evaluation
python prepare_external.py
cp ../../../src/comparisons/independent_evaluation/{external,summarize}.py .
python external.py
python summarize.py
cd ../../..
~~~

Preparation fingerprints the six Python helpers present at this stage. Copy the two worker scripts only after preparation. The worker uses 30 draws, saves scores and locks the choices before computing reference metrics. The results distinguish transfer with the DIV2K scale from selection on the noisy images of each dataset.

## Start with the published measurements

Run these commands from the repository root. Python 3.10+ and NumPy suffice for the first check. Plotting additionally uses Matplotlib. The optional checkpoint check needs PyTorch and the extracted model archive. No GPU is required for these checks.

```bash
python verify_release.py
python src/scalar/rebuild_grid.py
python results/plot.py
python verify_release.py --models ../MR2R-models-v1.0.0
```

The first check recomputes model averages from 7,800 rows, verifies the selected scales, and repeats 10,000 paired bootstrap draws per mixed setting. The optional check verifies both weight digests and strictly loads all 156 snapshots for a small CPU forward pass. These are the 78 core networks. The six Noise2Self baselines bring the total to 84 networks.

| File | Use |
| --- | --- |
| MODEL_INDEX.csv | Relative paths inside the extracted model asset, hashes, metrics and Q_selected flag |
| results/per_image.csv, models.csv | Individual measurements and per-model averages |
| results/groups.csv | chosen minimizes Q, lowest_MSE minimizes raw MSE, projected_best maximizes clipped PSNR |
| results/bootstrap.csv | Paired image resampling by mixed group, seed 20261219 |
| results/protocol.json, calibration.json | Recorded protocols, script hashes and BN metadata |
| results/scalar_design.txt, results/reference_intervals.csv | Candidate grids and coverage of the $N^\star$ reference intervals |
| results/grid.json | Six grids for Supplementary Table 2, with nine candidates per setting |

### Groups and tags

| Groups | Self-supervised tags per group | Supervised tag | Evaluation |
| --- | --- | --- | --- |
| pg_quarter, gg_quarter, gp_quarter | 9 tau tags | supervised | Full resolution, level 1 |
| pg_base, gg_base, gp_base | 9 tau tags | supervised | Full resolution, level 2 |
| poisson, gamma, gaussian | 5 a tags | sup | Central 512 by 512 crop |

Suffixes encode hundredths. For example, tau011 means 0.11 and a030 means 0.30. Level 1 uses gamma 0.0625, sigma 0.125 and ell 16. Level 2 uses gamma 0.25, sigma 0.25 and ell 4. PG uses gamma and sigma, GG uses ell and sigma, and GP uses ell and gamma. The single-noise comparisons use the networks trained in this study.

## Re-evaluate a released model

Use Linux with CUDA and one visible GPU. Install the matching PyTorch build first, then install the remaining dependencies with `python -m pip install -r requirements.txt`. The training protocols record PyTorch **2.5.1** for the 20 core GG models and **2.4.0a0+f70bd71a48.nv24.06** for the other 64 models, including all six Noise2Self baselines. Use separate environments. Device and software differences can change random draws or floating-point results. The replay checks the observation hashes and stops on mismatch. Keep Python assertions enabled and preserve source line endings.

Set VALID to the directory containing DIV2K 0801.png through 0900.png. Use a fresh output filename for each model.

```bash
export VALID=/data/DIV2K_valid_HR
export MODELS=../MR2R-models-v1.0.0
CUDA_VISIBLE_DEVICES=0 python evaluate.py --models "$MODELS" --validation "$VALID" --group pg_quarter --tag tau011 --output work/pg_tau011.csv
CUDA_VISIBLE_DEVICES=0 python evaluate.py --models "$MODELS" --validation "$VALID" --group pg_quarter --tag supervised --output work/pg_supervised.csv
CUDA_VISIBLE_DEVICES=0 python evaluate.py --models "$MODELS" --validation "$VALID" --group poisson --tag a030 --output work/poisson_a030.csv
```

The core evaluation uses the calibrated weights from epoch 600. Each self-supervised candidate averages 30 predictions from independent perturbations of the same observation. The score uses the squared norm of the mean prediction and the mean of 30 matched prediction–target inner products. The replay computes each product directly. Accumulating partial sums can change the last few digits. Single-noise replay uses two random streams and batches of four images.

Compute $Q$ and MSE before clipping. For PSNR and SSIM, clip the mean prediction to $[0,1]$ and average the per-image metrics. Each supervised reference uses one forward pass. We compared prediction budgets using mean clipped PSNR on DIV2K validation images and retained $J=30$. At this budget, the candidate with the lowest mean $Q$ is selected using only noisy validation images.

## Training and calibration sources

The mixed-noise training scripts import the noise models from `noise_models.py` and DnCNN from `train_candidates.py`. Use the group entry points below for the 600-epoch experiments. Running either module directly starts a separate training experiment with different settings.

Training used DIV2K images 0001–0800, batches of four random 512 × 512 crops and Adam for 600 epochs. The learning rate was 0.001 for epochs 1–200, 0.0001 for epochs 201–330 and 0.00001 for epochs 331–600. Use a separate workspace and private `/tmp` directory for each run because the full-image caches use fixed filenames.

Choose a run directory that does not yet exist. `prepare_run.py` creates it and links the input folders. `stage.py` starts training.

```bash
export REPO="$PWD"
export RUN=/scratch/pggp_run
export TRAIN=/data/DIV2K_train_HR
export VALID=/data/DIV2K_valid_HR
python prepare_run.py pggp "$TRAIN" "$VALID" "$RUN"
cd "$RUN/mixed_noise/training"
CUDA_VISIBLE_DEVICES=0 python stage.py pg_quarter
```

Use **gp_stage.py** for GP, for example `CUDA_VISIBLE_DEVICES=0 python gp_stage.py gp_base`. It logs FP32 retries for nonfinite forward losses. Use the **gg** variant of prepare_run.py with a new destination path that does not yet exist for GG and run stage.py with gg_quarter or gg_base. Each invocation schedules the supervised reference and nine candidates. Both variants use the same workspace layout.

For single-noise training in the pggp workspace, run both queue slots. The example uses two GPUs, one slot per visible device. Substitute gamma for poisson as needed. For gaussian change to the gaussian_run subdirectory first. The 600-epoch entry point imports helpers from train.py. Its own schedule and batch size control the experiment.

```bash
cd "$RUN/single_noise"
CUDA_VISIBLE_DEVICES=0 python cache.py poisson
CUDA_VISIBLE_DEVICES=0 python batch4_600/run600.py poisson 0
CUDA_VISIBLE_DEVICES=1 python batch4_600/run600.py poisson 1
```

After a complete group finishes, run sequential calibration in that same workspace. The scripts verify training outputs and manifests. The supervised input is Y and the self-supervised input is Z. Only the 800 training images contribute to BN statistics.

The `Q_selected` field in `summary.json` is a calibration diagnostic. `worker.py` uses five draws per candidate for mixed noise, Poisson and Gaussian, and ten for single-noise Gamma. To reproduce the reported selection at $J=30$, run `evaluate.py --new-run` for each calibrated candidate and select the one with the lowest mean $Q$.

```bash
cd "$RUN/mixed_noise/training"
export PYTHONPATH="$PWD"
export BN="$RUN/bn_calibration"
CUDA_VISIBLE_DEVICES=0 python "$BN/prepare.py" pg_quarter
CUDA_VISIBLE_DEVICES=0 python "$BN/worker.py" pg_quarter
CUDA_VISIBLE_DEVICES=0 python "$REPO/evaluate.py" --new-run --models "$BN" --validation "$VALID" --group pg_quarter --tag tau011 --output "$RUN/new.csv"
```

## Candidate perturbation scales

The interval $[\tau_L,\tau_U]$ derived from $N^\star$ provides a theoretical reference for choosing candidate perturbation scales. Each of the six settings has nine candidates spanning scales inside and outside its interval. In total, 41 scales fall inside and 13 outside. All nine candidates per setting enter the comparison by $Q$.

Run `python src/scalar/rebuild_grid.py` from the repository root. By default, the script finds the scale that minimizes the mean risk for each scan in `results/risk_points.csv`. It reconstructs each grid using the step size and four additional scales defined in `DESIGN` and listed in `results/scalar_design.txt`. It checks all three copies of `grid.json` and verifies the counts in `results/reference_intervals.csv`. The column `scan_center` gives the minimizing scale of the grid scan to five decimal places. The column `tstar` gives the minimizing scale of the single-prediction scalar risk at $N^\star$.

### Recompute the scalar quantities

In an empty working directory, set `REPO` and `TRAIN` as above. For PG Level 1, generate the noisy training statistics on CUDA, compute the interval on CPU and evaluate the scalar risk grid on CUDA.

```bash
CUDA_VISIBLE_DEVICES=0 python "$REPO/src/scalar/generate.py" "$TRAIN" pg
python "$REPO/src/scalar/scalar.py" 2 full pg_quarter
CUDA_VISIBLE_DEVICES=0 python "$REPO/src/scalar/risk.py" pg_quarter
```

For other settings, replace `pg` and `pg_quarter` with the noise family and group. The refinement factor in `scalar.py` is 2 for PG and GG and 8 for GP (Supplementary Section 5.5). The search checks neighboring integer risks around the reported threshold. Coarser checks are in `results/interval_diagnostics/`.

`risk.py` writes the scan to `curve.json`. The `candidates` field contains eight auxiliary scales derived from the scan minimum. To rebuild the nine training scales in `results/grid.json`, run `python src/scalar/rebuild_grid.py --curves /path/to/scans` from the repository root, with one `GROUP/curve.json` per setting. The script reads only `center` from each file and applies the spacing and extra scales in `DESIGN`. Use `--output rebuilt.json` to save a copy.

## Paper figures and Gaussian OLS check

Figures 2–4 and Supplementary Figure 4 show two different 112 x 112 crops from each of the same six DIV2K images. Supplementary Figure 5 shows 224 x 224 Kodak24 regions and 128 x 128 CBSD68 regions. The selected scales are fixed on DIV2K. The labels report full-image PSNR after clipping, before display resizing or quantization.

In examples.csv, main_top, main_left, main_size and main_panel_hash refer to Figures 2–4. The corresponding fields without the main_ prefix refer to the supplementary figures. The top and left coordinates are zero-based and shared across methods. Each panel hash is the SHA-256 of the concatenated uint8 RGB crop arrays in display order, before labels are added.

Run the following commands from the repository root. Plotting the OLS figure requires pandas. The first two commands write to `work/`. The last command generates Figure 5 and Supplementary Figures 2 and 3 in `figures/`.

~~~bash
python src/analysis/verify_gaussian_finite_sample.py --out work/ols
python src/analysis/make_supp_ols_figure.py --data results/analysis/gaussian_ols/gaussian_finite_sample_curves.csv --output work/supplement_ols_validation.png
python results/plot.py
~~~

The scalar simulation uses seed 20261009, 20,000 fits and 16 independent test samples per fit. The four plotted cases have k=q=1 and n equal to 8, 16, 32 or 64. See results/analysis/gaussian_ols/ for all cases and settings.

## Integrity

The experiment manifests and checkpoint configurations record the original filenames and SHA-256 digests. For files with updated names, paths or documentation, `source_map.json` maps each recorded digest to the filename and SHA-256 digest of the distributed copy. The external evaluation and Noise2Self verification scripts use `release_sources.py` to check these files.

SHA256SUMS.txt lists the distributed files prior to running any commands. From the extracted repository or model directory, run `sha256sum -c SHA256SUMS.txt` on Linux. Verify any downloaded weights before use.
