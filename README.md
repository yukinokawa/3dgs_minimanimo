# 3D Gaussian Splatting Project

## 1. Project Overview

This project is a school project based on **3D Gaussian Splatting** for novel view synthesis.

The goal of this project is to build and run a full 3D Gaussian Splatting pipeline, train a scene using a CUDA GPU environment, render novel views, and evaluate the rendering quality using quantitative metrics.

The project uses the official 3D Gaussian Splatting implementation as the baseline and organizes the experiment through custom Python scripts, configuration files, and a Colab notebook.

---

## 2. Main Objective

The main objectives of this project are:

- Build a 3D Gaussian Splatting training and rendering pipeline
- Train the `truck` scene using Google Colab GPU runtime
- Render novel views from the trained scene
- Evaluate rendering quality using PSNR, SSIM, and LPIPS
- Analyze the relationship between training iteration count, rendering quality, and training cost
- Organize final results for presentation and submission

---

## 3. Project Structure

```text
3dgs_minimanimo_submit/
├── 3dgs_minimanimo.ipynb
├── 3dgs_minimanimo.py
├── README.md
├── pyproject.toml
│
├── hybrid3dgs/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── runner.py
│   └── report.py
│
├── scripts/
│   ├── run_hybrid_pipeline.py
│   └── prepare_official_repo.py
│
├── configs/
│   ├── truck_colab.json
│   └── truck_example.json
│
├── tests/
│   ├── test_config.py
│   └── test_dataset.py
│
└── outputs/
    └── final_result/
        ├── result_summary.md
        ├── results.json
        ├── metrics.log
        ├── per_view.json
        ├── render.log
        ├── train.log
        ├── cfg_args
        ├── renders/
        └── gt/
```

---

## 4. File Description

### `3dgs_minimanimo.ipynb`

This is the main Colab notebook used for the experiment.

It includes the overall workflow:

- environment setup
- official 3DGS repository preparation
- dataset path configuration
- training execution
- rendering
- metric evaluation
- result organization

### `3dgs_minimanimo.py`

This is the Python script version of the notebook.

It is included for easier code inspection outside the notebook environment.

### `hybrid3dgs/`

This directory contains custom Python modules written for this project.

- `config.py`: loads and validates experiment configuration files
- `dataset.py`: checks the dataset directory structure
- `runner.py`: wraps the train, render, and metric stages
- `report.py`: organizes experiment summaries and output information

### `scripts/`

This directory contains executable scripts.

- `prepare_official_repo.py`: prepares the official 3DGS repository environment
- `run_hybrid_pipeline.py`: runs validation, training, rendering, and metric evaluation stages

### `configs/`

This directory contains experiment configuration files.

- `truck_colab.json`: configuration file for the Colab-based truck experiment
- `truck_example.json`: example configuration file

### `tests/`

This directory contains simple test files for checking configuration and dataset validation logic.

### `outputs/final_result/`

This directory contains the final result selected for submission.

It includes:

- `result_summary.md`: summary of the final experiment
- `results.json`: final metric summary
- `metrics.log`: metric evaluation log
- `per_view.json`: per-view metric results
- `render.log`: rendering log
- `train.log`: training log
- `cfg_args`: saved training configuration
- `renders/`: rendered novel-view images
- `gt/`: ground-truth images

Large intermediate files such as point cloud model files, checkpoints, TensorBoard event files, and full datasets are excluded from this submission to reduce file size.

---

## 5. Experiment Setting

| Item | Setting |
|---|---|
| Method | 3D Gaussian Splatting |
| Scene | truck |
| Platform | Google Colab Pro |
| GPU | NVIDIA A100 / G4 |
| Dataset format | COLMAP-style scene |
| Final iteration | 15000 |
| Evaluation split | test views |

---

## 6. Final Result

The final submitted result is based on the **15000-iteration** experiment.

| Metric | Value |
|---|---:|
| PSNR | 23.100359 |
| SSIM | 0.839782 |
| LPIPS | 0.200779 |

PSNR and SSIM are higher-is-better metrics.  
LPIPS is a lower-is-better perceptual distance metric.

---

## 7. How to Run

### 7.1 Run with Colab Notebook

Open the following notebook in Google Colab:

```text
3dgs_minimanimo.ipynb
```

Then run the cells in order.

The notebook contains the complete experimental workflow, including setup, training, rendering, and evaluation.

### 7.2 Run with Python Script

If running from terminal, use:

```bash
python3 scripts/run_hybrid_pipeline.py --config configs/truck_colab.json --stage all
```

Available stages include:

```text
validate
train
render
metrics
all
```

---

## 8. Implementation Note

This project uses the official 3D Gaussian Splatting repository as the baseline.

The CUDA rasterizer and core rendering components are from the official implementation.

The custom implementation in this project focuses on:

- configuration-based experiment control
- dataset structure validation
- pipeline execution wrapper
- train/render/metric stage organization
- result summary generation
- final result organization
- iteration-based rendering quality analysis

This project does not claim to implement the full CUDA rasterizer or the entire 3D Gaussian Splatting renderer from scratch.

---

## 9. Submission Note

The submitted zip file contains:

- source code
- Colab notebook
- configuration files
- simple tests
- final selected result files
- rendered images
- metric evaluation results

The following files are intentionally excluded:

- full dataset
- large point cloud files
- checkpoints
- TensorBoard event files
- `.git/`
- `__pycache__/`
- `.DS_Store`
- `__MACOSX/`

These files are not necessary for reviewing the implementation and final experiment result.
