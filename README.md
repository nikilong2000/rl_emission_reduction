# Reinforcement Learning for NOx Reduction in Hybrid Electric Vehicles

**A Soft Actor-Critic (SAC) agent drives a simulated diesel hybrid with 45% less tailpipe NOx than a rule-based controller, on a driving cycle it never saw in training.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO%20%7C%20SAC%20%7C%20TD3-008a17)
![Gymnasium](https://img.shields.io/badge/Gymnasium-custom%20environment-0b7285)
![LSTM surrogate](https://img.shields.io/badge/LSTM%20surrogate-ONNX%20%7C%20TensorFlow-ff6f00?logo=tensorflow&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20search-4b5bd6)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rl-hybrid-vehicle-nox-reduction-wltc-dark.png">
  <img alt="Cumulative tailpipe NOx and speed tracking on the WLTC: the SAC reinforcement learning agent emits 80 mg/km, the rule-based hybrid vehicle controller 147 mg/km" src="docs/figures/rl-hybrid-vehicle-nox-reduction-wltc-light.png">
</picture>

## Key results

| WLTC driving cycle            |     SAC agent | Rule-based controller |          Difference |
| ----------------------------- | ------------: | --------------------: | ------------------: |
| **Tailpipe NOx**              |  **80 mg/km** |             147 mg/km |            **−45%** |
| **Speed error (RMSE)**        | **1.76 km/h** |             2.29 km/h |            **−23%** |
| Battery charge, end vs. start |       +1.0 pp |               +0.3 pp | both sustain charge |
| Fuel burned                   |       1,730 g |               1,376 g |                +26% |

- **At the Euro 6 limit.** 80 mg/km is the Euro 6 NOx limit for diesel cars.
- **About 90% less NOx through staged training.** Compared with agents trained only to follow the speed, adding NOx and battery terms to the reward cut mean NOx by 93% for SAC and 90% for PPO, with no loss in speed tracking (10 seeds each).
- **22x faster simulation.** A full WLTC rollout dropped from 104.5 s to 4.8 s, which made large-scale training practical.
- **Reproducible in one command.** The trained policy is included: [run it yourself](#quick-start).

> **Scope:** these are simulation results for the best of 10 SAC seeds. That seed also ranked first on the separate tuning cycle, so it can be selected without looking at the WLTC. The 10-seed SAC average is 173 ± 41 mg/km, which does not beat the rule-based controller. Fuel use was not part of the reward.

## How it works

The agent replaces the energy management system (EMS) of a power-split hybrid. Every 0.5 s it decides how to split the work between combustion engine, electric motor and brake. Two LSTM neural networks stand in for the real vehicle.

![Control loop: a reinforcement learning agent sends engine speed, electric motor torque, fuel and brake commands to LSTM surrogate models of the combustion engine and hybrid drivetrain](docs/figures/rl-agent-lstm-surrogate-hev-control-loop.png)

The core loop, simplified from [`env.py`](02_rl_control/env.py):

```python
# One control step (0.5 s)
engine_rpm, motor_torque, fuel, brake = agent(observation)               # PPO, SAC or TD3

engine_torque, nox = lstm_engine(engine_rpm, fuel, t_ambient, p_ambient)  # engine + exhaust aftertreatment
speed, soc = lstm_drivetrain(engine_rpm, engine_torque, motor_torque, brake)

reward = (
    w_speed * exp(-0.5 * ((target_speed - speed) / 10) ** 2)              # follow the target speed
    - w_nox * min(nox / 0.4, 1)                                           # emit less NOx
    - w_soc * (soc - soc_start) ** 2                                      # keep the battery charged
    - brake_penalty - engine_restart_penalty                              # protect the hardware
)
```

Learning everything at once is hard, so training follows a two-phase curriculum:

```mermaid
flowchart LR
    A["<b>Phase 1</b><br/>Learn speed tracking<br/>PPO, SAC, TD3"] --> B["Optuna search<br/>10 seeds each"]
    B -- "best policy" --> C["<b>Phase 2</b><br/>Add NOx and<br/>battery rewards"]
    C --> D["Optuna search<br/>10 seeds each"]
    D -- "PPO, SAC" --> E["<b>Zero-shot test</b><br/>WLTC vs.<br/>rule-based controller"]
```

## Analysis

### Staged training cuts NOx by an order of magnitude

Each dot is one training run and the lines connect the mean of each stage. SAC ends lowest, PPO is the most consistent across seeds, and TD3 becomes unstable in phase 2.

![NOx emissions of PPO, SAC and TD3 across the reinforcement learning training pipeline, falling from 48-95 g to 4.5-10 g per cycle](02_rl_control/plots/phase2/analysis_plots/nox_pipeline_swarm_traj.png)

### The agents learn to avoid the engine's high-NOx region

The agents never see the engine map, only the NOx penalty. After phase 2 (coloured crosses) all three run the engine at lower torque than before (white crosses), further from the bright high-NOx area.

![Engine operating points of PPO, TD3 and SAC agents before and after multi-objective training on the measured NOx map of a diesel engine](02_rl_control/plots/phase2/analysis_plots/engine_map_nox_overlay.png)

### Results vary between seeds

All PPO seeds and most SAC seeds track the WLTC more accurately than the rule-based controller. Only two SAC seeds also emit less NOx, and one of them reaches the Euro 6 limit. This is why policy selection matters.

![Pareto front of speed tracking error versus NOx emissions on the WLTC for all PPO and SAC seeds compared with the rule-based controller](02_rl_control/plots/wltc_comparison/pareto_wltc.png)

## Quick start

Reproduce the headline result with the trained SAC agent. You need Python 3.12 and Git. The full repository is several GB, so this fetches only the 175 MB you need:

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/nikilong2000/rl_emission_reduction.git
cd rl_emission_reduction
git sparse-checkout set --no-cone '/*' '!/archive/' '!/reports/' '!/02_rl_control/TFM/' \
  '!/02_rl_control/data_train/drivetrain_*' '!/02_rl_control/data_train/ice_*' \
  '!/02_rl_control/logs_cluster_phase*/' '/02_rl_control/logs_cluster_phase2/logs/sac/phase2_seeds/seed_7_wltc/'
git checkout

python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python 02_rl_control/models/eval.py \
  02_rl_control/logs_cluster_phase2/logs/sac/phase2_seeds/seed_7_wltc/sac_phase2_seed_7_final.zip \
  --cycle wltc --output_dir results/sac_wltc
```

Metrics and plots are written to `results/sac_wltc/`. Expect `nox_g_per_km` ≈ 0.080 and `rmse_speed_kmph` ≈ 1.76.

To train your own agent, fetch the full training data first:

```bash
git sparse-checkout disable
python 02_rl_control/models/train.py --algorithm sac   # or ppo, td3
```

The full two-phase pipeline is described in [`02_rl_control`](02_rl_control/README.md).

## Repository structure

| Path                              | Content                                                                                |
| --------------------------------- | -------------------------------------------------------------------------------------- |
| [`02_rl_control/`](02_rl_control) | **The project:** environment, agents, hyperparameter search, trained policies, results |
| [`reports/`](reports)             | **Master's thesis** (PDF, 120 pages)                                                   |
| [`docs/figures/`](docs/figures)   | Figures used in this README                                                            |
| [`archive/`](archive)             | Earlier iterations and supporting material, not needed to reproduce the results        |

## Thesis and citation

This repository accompanies the master's thesis **[Reinforcement Learning Strategies for Minimising HEV Emissions](reports/master_thesis_reinforcement_learning_hev_emissions.pdf)** (Master's Degree in Artificial Intelligence, UPC, UB and URV, Barcelona, 2026).

```bibtex
@mastersthesis{longschiefelbein2026hev,
  author = {Schiefelbein, Niklas Long},
  title  = {Reinforcement Learning Strategies for Minimising {HEV} Emissions},
  school = {Universitat Polit{\`e}cnica de Catalunya (UPC)},
  year   = {2026},
  url    = {https://github.com/nikilong2000/rl_emission_reduction}
}
```

## Acknowledgements

- **Cecilio Angulo Bahón** (UPC) supervised the thesis, which was supported by the INIREC grant.
- **Markus Frey** and colleagues (IFS, University of Stuttgart, and FKFS) developed the LSTM vehicle models and the rule-based benchmark: [Data-Based Modeling of Power-Split Hybrids Using Cascaded Neural Networks](https://doi.org/10.4271/2025-01-0522), SAE 2025-01-0522.
- **Marcial Francisco Mosqueda Otero** (CTTC-UPC) built the ONNX models and inference library.
- **Artur Aubach Altes** wrote the earlier gradient-based controller in [`archive/controller_for_ICE_PG`](archive/controller_for_ICE_PG).
