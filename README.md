# PV-Multimachine-Type2-TSKF-DQL

Simulation code and raw results for the article

> T. M. Mahim, M. M. Rahman, A. S. N. Huda, S. I. Khan,
> "PV Farm linked Multimachine Network Control With Reinforcement Learning Based Adaptive Type-2-TSKF Inference"
> (revised manuscript, International Journal of Electrical Power & Energy Systems).

The code simulates a 12-bus power network with three synchronous generators and a PV farm (and an IEEE 39-bus variant).
It compares an interval type-2 Takagi–Sugeno–Kang fuzzy (type-2-TSKF) stabiliser, whose rule-group weights are
adjusted by a double Q-learning agent, with a PID stabiliser and a linear MPC. Every number, table and figure of the
article and its Supplementary Material can be regenerated from this repository.

## Requirements

Python 3.10 or newer and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Contents

| File | Content |
|---|---|
| `acpv/network.py` | 12-bus network data (Appendix B of the article), Newton–Raphson load flow, network reduction |
| `acpv/model.py` | two-axis generators, static exciters, PV array, boost stage, DC link, inverter and filter (Table 2), Runge–Kutta integrator |
| `acpv/sim.py` | closed-loop simulation, fault cases S1 and S2, DC-link voltage loop |
| `acpv/controllers.py` | type-2-TSKF stabiliser with double-Q weight scheduling (`T2TSKFController`), PID, linear MPC, and the crisp law of the first submission (`LegacyCIController`, Supplementary Section S3) |
| `acpv/metrics.py` | settling time, peak speed deviation, ISE, control effort, voltage ripple |
| `acpv/tuning.py` | equal-budget tuning of all controllers on the tuning faults |
| `acpv/train.py` | training of the agent, validation faults and random test faults |
| `acpv/net39.py` | IEEE 39-bus testbed (MATPOWER `case39` with a 300 MW PV farm at bus 16) |
| `experiments_12bus.py` | all 12-bus results |
| `rl_bias.py` | over-estimation analysis of single and double Q-learning |
| `experiments_39bus.py` | IEEE 39-bus study |
| `experiments_si.py` | Supplementary Section S3 and the Supplementary figures (`--figures-only` redraws the figures) |
| `screen_actions.py` | screening of the agent's action set |
| `make_figures.py` | figures of the main article |
| `results/` | raw results used in the article (`tune_*.json`, `exp12.json`, `logs12.npz`, `bias.json`, `exp39.json`, `logs39.npz`, `exp_si.json`, `action_screen.json`, `stats12.json`, `agent_seed0.npz`) |
| `figures/` | the figures as used in the article |
| `LICENSE` | Apache License 2.0 |

## Running

Tuning (run once per controller):

```
python3 -m acpv.tuning pid && python3 -c "from acpv.tuning import run_refine; run_refine('pid')"
python3 -m acpv.tuning mpc && python3 -c "from acpv.tuning import run_refine; run_refine('mpc')"
python3 -m acpv.tuning t2  && python3 -c "from acpv.tuning import run_refine; run_refine('t2')"
```

All experiments and figures after tuning (about 45 min on two CPU cores):

```
./run_all.sh
```

To redraw the figures from the stored results only:

```
python3 make_figures.py
python3 experiments_si.py --figures-only
```

Figures are written to `figures/` (set the environment variable `FIGDIR` to change this).
The random seeds are fixed in the scripts, so the runs are repeatable on the same software versions.

## Licence

This code is released under the Apache License 2.0 (see `LICENSE`).
Copyright 2026 Tanvir M. Mahim, M. Mosaddequr Rahman, A. S. Nazmul Huda and Shahidul I. Khan.

## How to cite

If you use this code, please cite the article listed at the top of this page.
