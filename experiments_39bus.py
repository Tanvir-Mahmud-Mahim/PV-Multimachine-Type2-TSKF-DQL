"""Scalability study on the IEEE 39-bus system (SI Section S6).

Same procedure as the 12-bus study with a reduced budget: equal-budget
random-search + local refinement tuning on tuning faults (buses 4, 21, 26),
RL training on random faults away from the test bus, evaluation on
S1-39 (bolted, bus 15, 250 ms), S2-39 (0.7 pu retained, bus 15, 350 ms) and
10 held-out random faults. Outputs results/exp39.json and results/logs39.npz.
"""
import json
import time
import numpy as np
from multiprocessing import Pool

from acpv.model import Plant
from acpv.net39 import solve_39bus, gen_params_39, pv_params_39
from acpv.sim import Scenario, simulate, retained_voltage_admittance
from acpv.metrics import metrics
from acpv.controllers import T2TSKFController, PIDController, MPCController
from acpv import tuning as T
from acpv import train as TR

BUDGET1, BUDGET2 = 100, 50
SEEDS = list(range(5))
TRAIN_BUSES_39 = [3, 4, 7, 8, 12, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29]
ALL_BUSES_39 = TRAIN_BUSES_39 + [15]


def make_plant():
    lf = solve_39bus()
    return Plant(lf=lf, gp=gen_params_39(lf), pp=pv_params_39())


def scen(plant):
    return {
        "S1-39": Scenario("S1-39", -1j * 1e4, bus=15, dur=0.25),
        "S2-39": Scenario("S2-39", retained_voltage_admittance(plant, 0.7, bus=15), bus=15, dur=0.35),
    }


def tune_scen(plant):
    return [Scenario("T1", -1j * 1e4, bus=4, dur=0.15, t_end=8.0),
            Scenario("T2", retained_voltage_admittance(plant, 0.4, bus=21), bus=21, dur=0.25, t_end=8.0),
            Scenario("T3", -1j * 1e4, bus=26, dur=0.20, t_end=8.0)]


def tune(which):
    plant = make_plant()
    scs = tune_scen(plant)
    rng = np.random.default_rng(12345)
    best = (np.inf, None)
    for _ in range(BUDGET1):
        if which == "t2":
            g = dict(k1=T._lu(rng, 1e-3, 5e-2), k2=T._lu(rng, 1e-3, 1.0),
                     Ke=T._lu(rng, 1e-3, 1.0, True), Km=T._lu(rng, 1e-4, 1e-1, True),
                     Kpsi=T._lu(rng, 1e-3, 1.0, True))
            mk = lambda g: T2TSKFController(g, ng=plant.ng, learner=None)
        elif which == "pid":
            g = dict(Kp=T._lu(rng, 0.1, 100, True), Ki=T._lu(rng, 0.1, 100, True),
                     Kd=T._lu(rng, 0.01, 10, True), Kp2=T._lu(rng, 0.1, 100, True),
                     Ki2=T._lu(rng, 0.1, 100, True), Kd2=T._lu(rng, 0.01, 10, True))
            mk = lambda g: PIDController(g, ng=plant.ng)
        else:
            g = dict(horizon=int(rng.choice([10, 20, 30])), q_speed=T._lu(rng, 1e1, 1e7), r_in=1.0)
            mk = lambda g: MPCController(plant, **{**g, "horizon": int(g["horizon"])})
        J = T.cost(plant, mk(g), scs)
        if J < best[0]:
            best = (J, g)
    T.REFINE = BUDGET2
    fixed = ("horizon", "r_in") if which == "mpc" else ()
    J2, g2 = T.refine(plant, scs, np.random.default_rng(54321), mk,
                      {k: (float(v) if not isinstance(v, int) else v) for k, v in best[1].items()},
                      best[0], fixed)
    return which, dict(J=best[0], gains=best[1], J_refined=J2, gains_refined=g2)


def test_faults(plant, n=10, seed=777):
    rng = np.random.default_rng(seed)
    return [TR.random_fault(plant, rng, ALL_BUSES_39, t_on=1.0, t_end=10.0) for _ in range(n)]


def run_seed(args):
    seed, gains = args
    plant = make_plant()
    rng = np.random.default_rng(1000 + seed)
    ctrl = T2TSKFController(gains, ng=plant.ng, learner="double", seed=seed)
    t0 = time.time()
    for ep in range(150):
        sc = TR.random_fault(plant, rng, TRAIN_BUSES_39)
        ctrl.training = True
        simulate(plant, ctrl, sc, record=False)
    wall = time.time() - t0
    ctrl.training = False
    S = scen(plant)
    res = TR.evaluate(plant, ctrl, list(S.values()) + test_faults(plant))
    return dict(seed=seed, wall=wall, eval=res)


def main():
    t0 = time.time()
    with Pool(2) as pool:
        tuned = dict(pool.map(tune, ["mpc", "pid", "t2"]))
    out = dict(tuning=tuned)
    plant = make_plant()
    S = scen(plant)
    tf = test_faults(plant)
    g = lambda w: tuned[w]["gains_refined"]
    ctrls = {"open-loop": None, "PID": PIDController(g("pid"), ng=plant.ng),
             "MPC": MPCController(plant, **{**g("mpc"), "horizon": int(g("mpc")["horizon"])}),
             "T2-fixed": T2TSKFController(g("t2"), ng=plant.ng, learner=None)}
    out["deterministic"], logs = {}, {}
    for name, c in ctrls.items():
        out["deterministic"][name] = {
            s.name: metrics(simulate(plant, c, s), t_on=s.t_on, dur=s.dur, t_end=s.t_end)
            for s in list(S.values()) + tf}
        for k, s in S.items():
            logs[f"{name}__{k}"] = simulate(plant, c, s)
    with Pool(2) as pool:
        out["rl"] = pool.map(run_seed, [(s, g("t2")) for s in SEEDS])
    out["runtime_s"] = time.time() - t0
    json.dump(out, open("results/exp39.json", "w"), indent=1, default=float)
    np.savez_compressed("results/logs39.npz", **{k: np.array(v, dtype=object) for k, v in logs.items()})
    print("done in %.0f s" % out["runtime_s"])


if __name__ == "__main__":
    main()
