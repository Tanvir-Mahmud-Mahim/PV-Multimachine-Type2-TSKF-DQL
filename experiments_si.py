"""Supplementary experiments: crisp conditional-inference law of the first
submission (tuned with the same protocol), SI figures and controller timing.
Outputs results/exp_si.json, figures/si_slg.pdf, figures/si_39bus.pdf

Use  python3 experiments_si.py --figures-only  to redraw the figures without
re-running the simulations."""
import json
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from acpv.model import Plant
from acpv.sim import simulate, standard_scenarios
from acpv.metrics import metrics
from acpv.controllers import LegacyCIController, T2TSKFController
from acpv import tuning as T
from acpv.train import test_set, load_gains

plt.rcParams.update({"font.size": 11, "font.family": "serif", "mathtext.fontset": "stix",
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.3})
COL = {"open-loop": "#8c8c8c", "PID": "#d62728", "MPC": "#ff7f0e", "T2-fixed": "#1f77b4",
       "T2-DQL": "#2ca02c"}
LS = {"open-loop": ":", "PID": "-.", "MPC": "--", "T2-fixed": "-", "T2-DQL": "-"}
LBL = {"open-loop": "No control", "PID": "PID", "MPC": "MPC", "T2-fixed": "Type-2-TSKF (nominal)",
       "T2-DQL": "Type-2-TSKF + DQL"}
OUT = os.environ.get("FIGDIR", "figures/")   # output folder for the figures


def tune_legacy(plant):
    scs = T.tuning_scenarios(plant)
    rng = np.random.default_rng(12345)
    best = (np.inf, None)
    for _ in range(T.BUDGET):
        g = dict(k1=T._lu(rng, 1e-3, 5e-2), k2=T._lu(rng, 1e-2, 1.0), k3=T._lu(rng, 0.1, 10),
                 Ke=T._lu(rng, 1e-5, 1e-2, True), Km=T._lu(rng, 1e-5, 1e-2, True),
                 Kpsi=T._lu(rng, 1e-4, 1e-1, True))
        J = T.cost(plant, LegacyCIController(g, learner=None), scs)
        if J < best[0]:
            best = (J, g)
    J2, g2 = T.refine(plant, scs, np.random.default_rng(54321),
                      lambda g: LegacyCIController(g, learner=None),
                      {k: float(v) for k, v in best[1].items()}, best[0])
    return dict(J=best[0], J_refined=J2, gains=g2)


def timing(plant):
    c = T2TSKFController(load_gains("t2"), learner="double")
    c.training = False
    sc = standard_scenarios(plant)["S1"]
    meas = dict(t=0.0, dw=np.array([1e-3, -2e-3, 5e-4]), vt=np.ones(3), v4=1.0,
                H=plant.gp[:, 0], faulted=False, x=plant.x0)
    c.reset()
    n = 20000
    t0 = time.perf_counter()
    for k in range(n):
        meas["t"] = k * 0.01
        meas["dw"] = meas["dw"] * 0.999
        c.act(meas)
    return (time.perf_counter() - t0) / n


def main():
    plant = Plant()
    out = {}
    tl = tune_legacy(plant)
    out["legacy_tuning"] = tl
    sc = standard_scenarios(plant)
    ts = test_set(plant)
    leg = LegacyCIController(tl["gains"], learner=None)
    out["legacy"] = {s.name: metrics(simulate(plant, leg, s), t_on=s.t_on, dur=s.dur, t_end=s.t_end)
                     for s in [sc["S1"], sc["S2"]] + ts}
    out["t_step_s"] = timing(plant)
    json.dump(out, open("results/exp_si.json", "w"), indent=1, default=float)
    si_figures()
    print("done")


def si_figures():
    os.makedirs(OUT, exist_ok=True)
    L = np.load("results/logs12.npz", allow_pickle=True)
    logs = {k.replace("__", "|"): L[k].item() for k in L.files}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for i in range(3):
        for nm in ("open-loop", "PID", "MPC", "T2-DQL"):
            lg = logs[f"{nm}|SLG"]
            ax[i].plot(lg["t"], lg["dw"][:, i] * 1e3, LS[nm], color=COL[nm], label=LBL[nm])
        ax[i].set_title(f"$G_{i + 1}$")
        ax[i].set_xlabel("Time (s)")
        ax[i].set_xlim(0, 10)
    ax[0].set_ylabel(r"$\Delta\omega$ ($10^{-3}$ pu)")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT + "si_slg.pdf")
    plt.close(fig)
    try:
        L39 = np.load("results/logs39.npz", allow_pickle=True)
        l39 = {k: L39[k].item() for k in L39.files}
        fig, ax = plt.subplots(2, 4, figsize=(13, 6.0), sharex=True)
        for r, s in enumerate(("S1-39", "S2-39")):
            for c, nm in enumerate(("open-loop", "PID", "MPC", "T2-fixed")):
                lg = l39[f"{nm}__{s}"]
                for g in range(lg["dw"].shape[1]):
                    ax[r, c].plot(lg["t"], lg["dw"][:, g] * 1e3, lw=0.9, color=plt.cm.tab10(g),
                                  label=f"G{30 + g}")
                ax[r, c].set_title(f"({'ab'[r]}) {s}: {LBL[nm]}", fontsize=10)
                ax[r, c].set_xlim(0, 10)
                if c == 0:
                    ax[r, c].set_ylabel(r"$\Delta\omega$ ($10^{-3}$ pu)")
                if r == 1:
                    ax[r, c].set_xlabel("Time (s)")
        h, lab = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=10, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   fontsize=10, title="Generator (bus number)", title_fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(OUT + "si_39bus.pdf")
        plt.close(fig)
    except FileNotFoundError:
        print("39-bus logs not found; si_39bus.pdf not produced")


if __name__ == "__main__":
    if "--figures-only" in sys.argv:
        si_figures()
    else:
        main()
