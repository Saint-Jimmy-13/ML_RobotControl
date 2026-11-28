# ML Robot Control — Learning Inverse Differential Kinematics

Data-driven position control in joint space for planar and spatial robotic manipulators without an analytical kinematic model. This project learns the inverse differential kinematics mapping

$$f(x, q, dx) \rightarrow dq$$

where $x \in \mathbb{R}^m$ is the current end-effector position, $q \in \mathbb{R}^n$ is the current joint configuration, $dx \in \mathbb{R}^m$ is the desired end-effector displacement, and $dq \in \mathbb{R}^n$ is the required joint displacement.

## Robots & Datasets

Experiments cover three robotic arms across two dataset collections (`v1` and `v2`):

| Robot | Type | Input Dim ($x, q, dx$) | Output Dim ($dq$) | Train / Test (`v1`) | Train / Test (`v2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Reacher3** | Planar 3-DoF ($m=2, n=3$) | 7 | 3 | 15,000 / 1,000 | 20,000 / 1,000 |
| **Reacher4** | Spatial 4-DoF ($m=3, n=4$) | 10 | 4 | 12,010 / 1,057 | 17,681 / 1,734 |
| **Reacher6** | Spatial 6-DoF ($m=3, n=6$) | 12 | 6 | 54,219 / 2,694 | 35,159 / 1,734 |

## Project Structure

```text
├── Datasets/                   # Train/test CSV datasets for Reacher3, Reacher4, Reacher6 (v1 & v2)
├── Output/                     # Pre-trained Keras models (.h5) and StandardScaler artifacts (.pkl)
├── Report/
│   ├── 1872078_MLHW1.pdf       # Project report
│   └── imgs/                   # Experiment figures used in the report
├── notebooks/
│   └── robot_control.ipynb     # Full exploratory/training Jupyter notebook (with saved outputs)
├── src/
│   ├── config.py               # Paths, robot configurations, and deterministic seed setup
│   ├── data.py                 # CSV loading and train-only StandardScaler preprocessing
│   ├── models.py               # Feedforward Neural Network and sklearn baselines (KNN, RF, SVR)
│   ├── plotting.py             # Training curves, residual histograms, and metric plots
│   ├── train.py                # CLI training & hyperparameter search pipeline
│   └── evaluate.py             # CLI evaluation of pre-trained models on test sets
├── Dockerfile                  # TensorFlow 2.13 GPU + Jupyter environment
├── build.bash                  # Build Docker image (mlhw1_robotcontrol:latest)
├── run.bash                    # Run container (CPU) — starts Jupyter by default or runs a command
├── rungpu.bash                 # Run container (NVIDIA GPU) — starts Jupyter or runs a command
└── requirements.txt            # Python dependencies
```

## Setup & Usage

### Option 1: Docker (Recommended)

Requires Docker (and NVIDIA Container Toolkit for GPU support).

```bash
# Build the image
./build.bash

# Start Jupyter Notebook on http://localhost:8888 (CPU or GPU)
./run.bash
./rungpu.bash
```

Both `run.bash` and `rungpu.bash` also accept any command to run non-interactively inside `/workspace`:

```bash
# Evaluate all pre-trained models in Output/
./run.bash python3 -m src.evaluate

# Quick training smoke test on Reacher3 v1 (without overwriting Output/)
./rungpu.bash python3 -m src.train --robots Reacher3 --versions v1 --quick --no-show
```

### Option 2: Local Python Environment

Tested with Python 3.8–3.11 and TensorFlow 2.13.0:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Evaluate pre-trained models
python3 -m src.evaluate

# Train all models (or filter by robot / dataset version)
python3 -m src.train --robots Reacher3 Reacher4 --versions v1 --no-show --plots-dir plots
```

## Pre-trained Model Evaluation

Running `python3 -m src.evaluate` loads the saved models and scalers from `Output/` and evaluates them on the held-out test sets (`Datasets/reacher*_test_*.csv`):

| Robot | Version | Test Samples | Test $R^2$ | Test MSE (Scaled) | Test MSE (Raw) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Reacher3** | `v1` | 1,000 | 0.7330 | 0.2766 | 0.000598 |
| **Reacher3** | `v2` | 1,000 | 0.5446 | 0.4950 | 0.001838 |
| **Reacher4** | `v1` | 1,057 | 0.6865 | 0.3255 | 0.000886 |
| **Reacher4** | `v2` | 1,734 | 0.5944 | 0.3702 | 0.001064 |
| **Reacher6** | `v1` | 2,694 | 0.4412 | 0.5598 | 0.002336 |
| **Reacher6** | `v2` | 1,734 | 0.1374 | 0.8781 | 0.002246 |

### Key Findings

- **Feedforward Neural Networks** (pyramid MLP architectures such as `[512, 256, 128, 64, 32]` and `[512, 256, 128, 64]`) consistently achieved the strongest validation and test accuracy on Reacher3 and Reacher4 compared to KNN, Random Forest, and SVR baselines.
- **Kinematic Redundancy** in the 6-DoF Reacher6 manipulator creates a one-to-many inverse mapping where multiple joint displacements produce the same end-effector displacement, causing MSE-trained supervised regression to average across valid solutions and degrade generalization.

See [Report/1872078_MLHW1.pdf](Report/1872078_MLHW1.pdf) for the full experimental analysis.

## License

The source code, scripts, notebook, and report in this repository are licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

The datasets in `Datasets/` were provided as part of the *Machine Learning (2025/26)* course at Sapienza University of Rome (Prof. Luca Iocchi) and remain subject to their original academic course terms.

