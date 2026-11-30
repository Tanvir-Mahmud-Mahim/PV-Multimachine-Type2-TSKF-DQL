"""All 12-bus experiments reported in the revised manuscript and SI.

Usage:  python3 experiments_12bus.py            (runs everything, ~1 h on 2 cores)
Outputs: results/exp12.json, results/logs12.npz
"""
import json
import time
import numpy as np
from multiprocessing import Pool

from acpv.model import Plant
from acpv.sim import simulate, standard_scenarios, Scenario
from acpv.metrics import metrics
from acpv.controllers import T2TSKFController, PIDController, MPCController
from acpv.train import (train, load_gains, test_set, validation_set,
                        evaluate)
from acpv.network import ybus, kron_reduce

SEEDS = list(range(10))
GAMMA = 0.95


def mpc_gains():
    g = load_gains("mpc")
    g["horizon"] = int(g["horizon"])
    return g


def baselines(plant):
    return {
        "PID": PIDController(load_gains("pid")),
        "MPC": MPCController(plant, **mpc_gains()),
        "T2-fixed": T2TSKFController(load_gains("t2"), learner=None),
        "T1-fixed": T2TSKFController(load_gains("t2"), learner=None, type2=False),
    }


def mc_bias(ctrl, plant, scenarios):
    """Mean (Q-hat - realised discounted return) over greedy evaluation runs."""
    diffs = []
    for sc in scenarios:
        simulate(plant, ctrl, sc)
        pairs = [(rec[0], rec[1]) for rec in ctrl.trace["qhat"] if rec[2] >= sc.t_on]
        Rs = [R for _, R in pairs]
        for k, (q, R) in enumerate(pairs):
            if R is None:
                break
            G, disc = 0.0, 1.0
            for Rj in Rs[k:]:
                if Rj is None:
                    break
                G += disc * Rj
                disc *= GAMMA
            diffs.append(q - G)
    return float(np.mean(diffs)) if diffs else np.nan


VARIANTS = {
    "T2-DQL":      dict(type2=True, learner="double", reward="norm"),
    "T1-DQL":      dict(type2=False, learner="double", reward="norm"),
    "T2-QL":       dict(type2=True, learner="single", reward="norm"),
    "T2-DQL-quad": dict(type2=True, learner="double", reward="quad"),
    "T2-DQL-quadU": dict(type2=True, learner="double", reward="quad_effort"),
}


def run_seed(args):
    variant, seed = args
    plant = Plant()
    sc = standard_scenarios(plant)
    ts = test_set(plant)
    val = validation_set(plant)
    ctrl, info = train(seed, plant=plant, val=val, **VARIANTS[variant])
    res = evaluate(plant, ctrl, [sc["S1"], sc["S2"]] + ts)
    out = dict(variant=variant, seed=seed, wall=info["wall"], curve=info["curve"],
               transitions=info["transitions"], episodes=info["episodes"], eval=res)
    if variant in ("T2-DQL", "T2-QL"):
        out["bias"] = mc_bias(ctrl, plant, val + [sc["S1"], sc["S2"]])
    if variant == "T2-DQL" and seed == 0:
        # keep the trained tables for the figures
        np.savez("results/agent_seed0.npz", Q1=ctrl.Q1, Q2=ctrl.Q2)
    return out


# -----------------------------------------------------------------------------
def slg_shunt(plant, bus=5, x2=0.25):
    """Equivalent positive-sequence shunt for a bolted single-line-to-ground
    fault: Z_eq = Z2_th + Z0_th (sequence-network method).
    Negative sequence: network + loads + generators (x2); inverter open.
    Zero sequence: lines with R0 = 3R1, X0 = 3X1; generator step-up branches
    (buses 1-4 to 7, 9, 10, 11) are delta(gen)/grounded-wye(network)
    transformers -> shunt x_t at the network-side bus; loads ungrounded."""
    lf = plant.lf
    sh2 = dict(lf["yload"])
    for b in lf["gen_buses"]:
        sh2[b] = sh2.get(b, 0) + 1.0 / (1j * x2)
    Y2 = ybus(lf["n"], lf["lines"], sh2)
    Z2 = np.linalg.inv(Y2)[bus - 1, bus - 1]
    step_up = {(1, 7), (2, 9), (3, 10), (4, 11)}
    lines0 = []
    sh0 = {}
    for f, t, r, x, bh in lf["lines"]:
        if (int(f), int(t)) in step_up:
            sh0[int(t)] = sh0.get(int(t), 0) + 1.0 / complex(r, x)
        else:
            lines0.append([f, t, 3 * r, 3 * x, bh])
    n = lf["n"]
    Y0 = ybus(n, np.array(lines0), sh0)
    Y0 += np.eye(n) * 1e-9j                     # keep isolated nodes regular
    Z0 = np.linalg.inv(Y0)[bus - 1, bus - 1]
    return 1.0 / (Z2 + Z0), Z2, Z0


def lossy_correction(plant, log):
    """Size of the transfer-conductance (non-conservative) term relative to the
    kinetic energy along a post-fault trajectory (Section 4.5.2)."""
    lf, gp = plant.lf, plant.gp
    keep = [b - 1 for b in lf["gen_buses"]]
    sh = dict(lf["yload"])
    for i, b in enumerate(lf["gen_buses"]):
        sh[b] = sh.get(b, 0) + 1.0 / (1j * gp[i, 4])
    Yr = kron_reduce(ybus(lf["n"], lf["lines"], sh), keep)
    G, B = Yr.real, Yr.imag
    off = ~np.eye(len(keep), dtype=bool)
    ratio = float(np.max(np.abs(G[off]) / np.abs(B[off])))
    return dict(max_G_over_B=ratio, Gij=G[off].tolist(), Bij=B[off].tolist())


def main():
    t0 = time.time()
    out = {}
    plant = Plant()
    sc = standard_scenarios(plant)
    ts = test_set(plant)
    # ---- deterministic controllers on S1, S2 and the 20-fault test set -----
    det = {"open-loop": None, **baselines(plant)}
    out["deterministic"] = {}
    logs = {}
    for name, c in det.items():
        out["deterministic"][name] = evaluate(plant, c, [sc["S1"], sc["S2"]] + ts) if c is not None \
            else {s.name: metrics(simulate(plant, None, s), t_on=s.t_on, dur=s.dur, t_end=s.t_end)
                  for s in [sc["S1"], sc["S2"]] + ts}
        for s in ("S1", "S2"):
            logs[f"{name}|{s}"] = simulate(plant, c, sc[s])
    # ---- control-scheme cases (excitation only / PV only / combined) --------
    out["schemes"] = {}
    for scheme in ("exc", "pv", "both"):
        for name in ("PID", "MPC", "T2-fixed"):
            if name == "PID":
                g = dict(load_gains("pid"))
                if scheme == "exc":
                    g.update(Kp2=0.0, Ki2=0.0, Kd2=0.0)
                if scheme == "pv":
                    g.update(Kp=0.0, Ki=0.0, Kd=0.0)
                c = PIDController(g)
            elif name == "MPC":
                c = MPCController(plant, **mpc_gains())
                if scheme == "exc":
                    c.K[-1, :] = 0.0
                if scheme == "pv":
                    c.K[:-1, :] = 0.0
            else:
                g = dict(load_gains("t2"))
                if scheme == "exc":
                    g.update(Km=0.0, Kpsi=0.0)
                if scheme == "pv":
                    g.update(Ke=0.0)
                c = T2TSKFController(g, learner=None)
            lg = simulate(plant, c, sc["S1"])
            logs[f"scheme-{scheme}|{name}|S1"] = lg
            out["schemes"][f"{scheme}|{name}"] = metrics(lg)
    # ---- RL variants over seeds --------------------------------------------------
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    with Pool(2) as pool:
        rl = pool.map(run_seed, jobs)
    out["rl"] = rl
    # ---- proposed (seed 0) traces for the figures -------------------------------
    ctrl, info = train(0, plant=plant, val=validation_set(plant))
    for s in ("S1", "S2"):
        lg = simulate(plant, ctrl, sc[s])
        logs[f"T2-DQL|{s}"] = lg
        logs[f"T2-DQL-trace|{s}"] = {k: np.array(v, dtype=object if k == "qhat" else float)
                                     for k, v in ctrl.trace.items() if k != "qhat"}
    # ---- saturation sensitivity (controllers tuned without saturation) ---------
    psat = Plant(sat_on=True)
    scs = standard_scenarios(psat)
    out["saturation"] = {}
    for name, c in {"open-loop": None, **baselines(psat), "T2-DQL": ctrl}.items():
        for s in ("S1", "S2"):
            out["saturation"][f"{name}|{s}"] = metrics(simulate(psat, c, scs[s]))
    # ---- single-line-to-ground fault at bus 5 ------------------------------------
    yslg, Z2, Z0 = slg_shunt(plant)
    slg = Scenario("SLG", yslg)
    out["slg"] = dict(Z2=[Z2.real, Z2.imag], Z0=[Z0.real, Z0.imag], res={})
    for name, c in {"open-loop": None, **baselines(plant), "T2-DQL": ctrl}.items():
        lg = simulate(plant, c, slg)
        logs[f"{name}|SLG"] = lg
        out["slg"]["res"][name] = metrics(lg)
    # ---- lossy-network correction --------------------------------------------------
    out["lossy"] = lossy_correction(plant, logs["T2-fixed|S1"])
    out["runtime_s"] = time.time() - t0
    json.dump(out, open("results/exp12.json", "w"), indent=1, default=float)
    np.savez_compressed("results/logs12.npz",
                        **{k.replace("|", "__"): np.array(v, dtype=object) for k, v in logs.items()})
    print("done in %.0f s" % out["runtime_s"])


if __name__ == "__main__":
    main()
