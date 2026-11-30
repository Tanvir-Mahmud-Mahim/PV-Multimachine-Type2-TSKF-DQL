"""Equal-budget random-search tuning of all controllers on a dedicated
TUNING scenario set that is disjoint from the test scenarios S1/S2
(fault bus 5) and from the RL training distribution."""
import json
import numpy as np

from .model import Plant
from .sim import Scenario, simulate, retained_voltage_admittance
from .metrics import metrics
from .controllers import T2TSKFController, PIDController, MPCController

BUDGET = 150


def tuning_scenarios(plant):
    return [
        Scenario("T1", -1j * 1e4, bus=7, dur=0.15, t_end=8.0),
        Scenario("T2", retained_voltage_admittance(plant, 0.4, bus=10), bus=10, dur=0.25, t_end=8.0),
        Scenario("T3", -1j * 1e4, bus=12, dur=0.20, t_end=8.0),
    ]


def admissible(plant, ctrl, t_end=2.0, tol=1e-3):
    """A candidate is admissible only if it leaves the undisturbed operating
    point at rest (no self-sustained oscillation / limit cycle)."""
    sc = Scenario("no-fault", 0j, t_on=1e9, dur=0.0, t_end=t_end)
    log = simulate(plant, ctrl, sc)
    return (not log["unstable"]) and np.max(np.abs(log["u"])) < tol


def cost(plant, ctrl, scs):
    if not admissible(plant, ctrl):
        return 1e3
    J = 0.0
    for sc in scs:
        m = metrics(simulate(plant, ctrl, sc), t_end=sc.t_end)
        if not m["stable"]:
            return 1e3
        J += m["ISE"] / 1e-4 + 0.1 * m["CE"]
    return J / len(scs)


def _lu(rng, lo, hi, signed=False):
    v = 10 ** rng.uniform(np.log10(lo), np.log10(hi))
    return v * (rng.choice([-1, 1]) if signed else 1)


def tune_t2(plant, scs, rng):
    best = (np.inf, None)
    hist = []
    for _ in range(BUDGET):
        g = dict(k1=_lu(rng, 1e-3, 5e-2), k2=_lu(rng, 1e-3, 1.0),
                 Ke=_lu(rng, 1e-3, 1.0, True), Km=_lu(rng, 1e-4, 1e-1, True),
                 Kpsi=_lu(rng, 1e-3, 1.0, True))
        J = cost(plant, T2TSKFController(g, learner=None), scs)
        hist.append(J)
        if J < best[0]:
            best = (J, g)
    return best, hist


def tune_pid(plant, scs, rng):
    best = (np.inf, None)
    hist = []
    for _ in range(BUDGET):
        g = dict(Kp=_lu(rng, 0.1, 100, True), Ki=_lu(rng, 0.1, 100, True),
                 Kd=_lu(rng, 0.01, 10, True), Kp2=_lu(rng, 0.1, 100, True),
                 Ki2=_lu(rng, 0.1, 100, True), Kd2=_lu(rng, 0.01, 10, True))
        J = cost(plant, PIDController(g), scs)
        hist.append(J)
        if J < best[0]:
            best = (J, g)
    return best, hist


def tune_mpc(plant, scs, rng):
    best = (np.inf, None)
    hist = []
    for _ in range(BUDGET):
        g = dict(horizon=int(rng.choice([10, 20, 30, 40])),
                 q_speed=_lu(rng, 1e1, 1e7), r_in=1.0)
        J = cost(plant, MPCController(plant, **g), scs)
        hist.append(J)
        if J < best[0]:
            best = (J, g)
    return best, hist


if __name__ == "__main__":
    import sys
    which = sys.argv[1]
    plant = Plant()
    scs = tuning_scenarios(plant)
    rng = np.random.default_rng(12345)
    fn = dict(t2=tune_t2, pid=tune_pid, mpc=tune_mpc)[which]
    (J, g), hist = fn(plant, scs, rng)
    print(which, "best J =", J, g)
    json.dump(dict(J=J, gains=g, hist=hist), open(f"results/tune_{which}.json", "w"), indent=1)


# -----------------------------------------------------------------------------
#  Stage 2: local refinement around the stage-1 optimum (equal budget)
# -----------------------------------------------------------------------------
REFINE = 100


def refine(plant, scs, rng, make, g0, J0, fixed=()):
    best_g, best_J = dict(g0), J0
    sigma = 0.5
    for it in range(REFINE):
        g = {}
        for k, v in best_g.items():
            if k in fixed or not isinstance(v, (float, np.floating)) or v == 0:
                g[k] = v
            else:
                g[k] = float(v * np.exp(sigma * rng.standard_normal()))
        J = cost(plant, make(g), scs)
        if J < best_J:
            best_g, best_J = g, J
        if it == REFINE // 2:
            sigma = 0.2
    return best_J, best_g


def run_refine(which):
    plant = Plant()
    scs = tuning_scenarios(plant)
    rng = np.random.default_rng(54321)
    d = json.load(open(f"results/tune_{which}.json"))
    makers = dict(
        t2=lambda g: T2TSKFController(g, learner=None),
        pid=lambda g: PIDController(g),
        mpc=lambda g: MPCController(plant, **{**g, "horizon": int(g["horizon"])}),
    )
    fixed = ("horizon", "r_in") if which == "mpc" else ()
    J, g = refine(plant, scs, rng, makers[which], d["gains"], d["J"], fixed)
    d.update(J_refined=J, gains_refined=g)
    json.dump(d, open(f"results/tune_{which}.json", "w"), indent=1)
    print(which, "stage-1 J =", d["J"], "-> refined J =", J, g)
