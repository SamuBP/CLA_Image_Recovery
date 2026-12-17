# Project 3 — Recovering Images from Missing Data

*Computational Linear Algebra for Large-Scale Problems*

## Authors

| Name and surname | Student ID |
| --- | --- |
| Bello Parcianello Samuele | `s376078` |
| Salvetti Chiara | `s368908` |
| Zardo Alice | `s376984` |

## Research question

**Under which sampling patterns and rank assumptions does low-rank image completion substantially outperform local interpolation?** We study how the distribution and fraction of observed pixels, the target rank, and measurement noise affect recovery. We also examine how ALS initialization influences convergence and how runtime and memory requirements change with image resolution.

We model an image as a matrix and use regularized alternating least squares (ALS) to fit a low-rank product to the observed training entries. Each update solves a regularized least-squares problem for one factor with the other fixed. A truncated SVD of a zero-filled image would treat missing pixels as zeros in its objective. Here it initializes ALS, whose data-fitting term uses only the training mask. We compare ALS with mean filling and local linear interpolation. An entirely unobserved row provides no measurements for its row factor, and regularization makes the corresponding ALS prediction zero.

## Data and evaluation

The dataset contains nine images grouped visually as smooth, structured, or textured. Images are converted to grayscale, center-cropped to a square, resized with Lanczos resampling, and represented as `float64` matrices with intensities in `[0, 1]`. The spectral study uses 256 × 256 images. Mount Fuji, Aloe Vera, Water Bubbles, and Orange Tree span different rates of singular-value decay in the recovery studies. [Image catalog and dataset references](images/SOURCES.md)

The main study uses random sampling and a single missing square block at 30%, 50%, and 70% requested observation coverage, with three seeded replicates and ALS ranks 2, 5, 10, 20, and 40. Methods share the same training pixels. A held-out 10% of the acquired pixels is used to select the ALS rank. The primary metric is relative Frobenius error on the never-acquired pixels, evaluated against the clean image. Seeds and solver settings are defined in the notebooks and relevant exports. Reported timings depend on the machine, and the memory figures estimate storage for the main ALS arrays.

## Setup and tests

Run the following commands from the repository root with Python 3.12. The environment was verified with Python 3.12.2 on Windows.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests/test_project.py
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tests/test_project.py
```

The verification script uses small examples with known answers to exercise image processing, masks, metrics, baselines, ALS, and the train/validation/test protocol.

## Repository and notebook workflow

`src/` contains the numerical routines, experiment runner, and shared plotting functions. `images/` provides the dataset and its catalog, `tests/` holds the verification script, and `results/` contains the saved experiment data.

Open the notebooks with a Jupyter-compatible frontend and select the kernel from `.venv`. The kernel's working directory must be `notebooks/` so that relative paths to `src/`, `images/`, and `results/` resolve correctly. The existing notebook outputs can be read directly. To regenerate all outputs, run the notebooks in the order shown below in a working copy with an existing `results/` directory. Full execution reruns the fits and overwrites their exports, including measured timings. Notebook 04 reads the CSV and NPZ produced by Notebook 03.

| Notebook | Study | Saved files in `results/` |
| --- | --- | --- |
| [01 — Image spectra](notebooks/01_image_spectra.ipynb) | Spectral decay, energy ranks, and best low-rank approximation error | `image_spectral_summary.csv`, `image_spectra.npz` |
| [02 — Sampling masks](notebooks/02_sampling_masks.ipynb) | Five mask geometries, realized coverage, and fully missing rows and columns | `mask_summary.csv`, `sampling_masks.npz` |
| [03 — Rank and sampling](notebooks/03_rank_and_sampling.ipynb) | Recovery phase diagrams, baseline comparisons, and reconstruction examples | `rank_and_sampling_candidates.csv`, `rank_and_sampling_examples.npz` |
| [04 — Noise and geometry](notebooks/04_noise_and_geometry.ipynb) | Geometry and Gaussian noise at fixed rank, with an unobserved-row example | `noise_and_geometry_runs.csv` |
| [05 — Convergence and scaling](notebooks/05_convergence_and_scaling.ipynb) | SVD and random starts, residual and validation histories, and scaling from 64 × 64 to 512 × 512 | `convergence_runs.csv`, `convergence_history.csv`, `scaling_runs_64_to_512.csv` |

## Main finding

Local interpolation had lower test error than validation-selected ALS in all 72 paired comparisons. Among 120 fixed-rank settings, only Mount Fuji with a single missing block at 70% requested coverage and rank 2 met the study's substantial-improvement criterion of at least a 10% median paired error reduction and wins in a majority of replicates. ALS won two of three replicates in that setting, and the median of the paired relative error reductions was 34.9%. Validation selected rank 10 for all three acquisitions in that setting, and interpolation beat rank-10 ALS in each one. [Rank and sampling study](notebooks/03_rank_and_sampling.ipynb)

## Project report

The project report will accompany the repository when complete. It will cover the mathematical formulation, the experimental design, and the interpretation and limitations of the results.
