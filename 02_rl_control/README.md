# Reinforcement learning control of a hybrid electric vehicle

Source code, trained policies and results of the project. See the [main README](../README.md) for an overview and the headline results.

## Where to look first

| File | What it does |
|---|---|
| [`env.py`](env.py) | `EmissionControlEnv`: Gymnasium environment with the LSTM vehicle models, action limits and reward |
| [`models/train.py`](models/train.py) | Trains PPO, SAC or TD3 with Stable-Baselines3 |
| [`models/eval.py`](models/eval.py) | Evaluates a trained policy and writes metrics and plots |
| [`models/config_rewards.py`](models/config_rewards.py) | Reward weights |

## Environment

| | Signals |
|---|---|
| **Actions** (4, continuous) | Engine on/off and speed (900 to 4,000 rpm), electric motor torque (±421 Nm), fuel injection (3 to 70 mg), mechanical brake (0 to 100%) |
| **Observations** (12) | Vehicle speed, speed error, battery state of charge (SOC) and its deviation, engine torque, engine speed, fuel, tailpipe NOx, motor torque, brake, time since the last engine switch, catalyst (SCR) temperature |
| **Reward** | Speed tracking minus penalties for NOx, SOC deviation, braking and engine restarts |
| **Time step** | 0.5 s |

## Training pipeline

Run everything from the repository root. The matching SLURM job scripts are in [`bash_scripts/`](bash_scripts).

| Step | Script in `hyperparameter_search/` |
|---|---|
| 1. Phase 1 hyperparameter search (speed tracking) | `tune_hpo.py` |
| 2. Phase 1 training over 10 seeds | `run_seeds.py` |
| 3. Pick the best phase 1 policy | `select_best_seed.py` |
| 4. Phase 2 reward-weight grid | `run_phase2_cell.py` |
| 5. Phase 2 reward-weight search | `tune_phase2_hpo.py` |
| 6. Phase 2 training over 10 seeds | `run_phase2_seed.py` |
| 7. Zero-shot evaluation on the WLTC | `eval_wltc_baseline.py` |

## Folders

| Path | Content |
|---|---|
| `plant_lstms/` | LSTM models of the engine and drivetrain (TensorFlow and ONNX) |
| `data_train/` | Driving data for training and evaluation, including the WLTC |
| `engine_map/` | Measured engine map and fuel-consumption (BSFC) map generation |
| `logs_cluster_phase1/`, `logs_cluster_phase2/` | Trained policies, training logs and evaluation data |
| `plots/`, `plotting_modules/`, `plotting.py` | Figures and the code that creates them |
| `utils/`, `misc/` | Helper functions, data preprocessing, manual controller |
| `vendor/` | ONNX inference library by CTTC-UPC (MIT license) |
| `TFM/` | LaTeX source of the thesis and the defence slides |

The raw output of the rule-based benchmark (`rule_based_results/`) is not published. Its summary metrics are in [`plots/wltc_comparison`](plots/wltc_comparison/summary_table_wltc.md).
