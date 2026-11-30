#!/bin/bash
# Full pipeline after tuning (tuning: acpv.tuning + run_refine for pid, mpc, t2)
set -e
cd "$(dirname "$0")"
python3 screen_actions.py      > results/screen.log 2>&1
python3 experiments_12bus.py   > results/exp12.log 2>&1
python3 rl_bias.py             > results/bias.log 2>&1
python3 experiments_39bus.py   > results/exp39.log 2>&1
python3 experiments_si.py      > results/exp_si.log 2>&1
python3 make_figures.py        > results/figs.log 2>&1
echo ALLDONE >> results/exp12.log
