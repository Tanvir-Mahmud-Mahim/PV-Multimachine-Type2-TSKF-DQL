"""Offline training of the double-Q weight-scheduling agent and evaluation.

Training distribution: three-phase faults at buses {6,7,8,9,10,11,12},
retained voltage U(0, 0.8) pu, duration U(0.10, 0.35) s, fault at t=0.5 s,
episode length 5 s. The test bus (bus 5) is never used for training.
"""
import json
import time
import numpy as np

from .model import Plant
from .sim import Scenario, simulate, retained_voltage_admittance
from .metrics import metrics
from .controllers import T2TSKFController

TRAIN_BUSES = [6, 7, 8, 9, 10, 11, 12]
N_EPISODES = 200
VAL_EVERY = 20


def random_fault(plant, rng, buses, t_on=0.5, t_end=5.0):
    bus = int(rng.choice(buses))
    vr = rng.uniform(0.0, 0.8)
    dur = rng.uniform(0.10, 0.35)
    yf = -1j * 1e4 if vr < 0.02 else retained_voltage_admittance(plant, vr, bus=bus)
    return Scenario(f"b{bus}_v{vr:.2f}_d{dur:.2f}", yf, bus=bus, t_on=t_on, dur=dur, t_end=t_end)


def load_gains(which="t2"):
    d = json.load(open(f"results/tune_{which}.json"))
    return d.get("gains_refined", d["gains"])


def validation_set(plant, n=5, seed=4242):
    rng = np.random.default_rng(seed)
    return [random_fault(plant, rng, TRAIN_BUSES) for _ in range(n)]


def train(seed, type2=True, learner="double", reward="norm", n_ep=N_EPISODES,
          plant=None, gains=None, verbose=False, val=None):
    plant = plant or Plant()
    gains = gains or load_gains("t2")
    rng = np.random.default_rng(1000 + seed)
    ctrl = T2TSKFController(gains, type2=type2, learner=learner, reward=reward, seed=seed)
    returns, td_mean, curve, t_val = [], [], [], 0.0
    t0 = time.time()
    for ep in range(n_ep):
        if val is not None and ep % VAL_EVERY == 0:
            tv = time.time()
            ctrl.training = False
            vi = [metrics(simulate(plant, ctrl, sc), t_on=sc.t_on, dur=sc.dur, t_end=sc.t_end)["ISE"]
                  for sc in val]
            curve.append((ep, float(np.mean(vi))))
            t_val += time.time() - tv
        sc = random_fault(plant, rng, TRAIN_BUSES)
        ctrl.training = True
        simulate(plant, ctrl, sc, record=False)
        returns.append(float(np.sum(ctrl.trace["r"])))
        td_mean.append(float(np.mean(ctrl.trace["td"])) if ctrl.trace["td"] else np.nan)
        if verbose and ep % 25 == 0:
            print(f"  seed {seed} ep {ep:4d} return {returns[-1]:9.2f} eps {ctrl.eps:.3f}")
    if val is not None:
        ctrl.training = False
        vi = [metrics(simulate(plant, ctrl, sc), t_on=sc.t_on, dur=sc.dur, t_end=sc.t_end)["ISE"]
              for sc in val]
        curve.append((n_ep, float(np.mean(vi))))
    wall = time.time() - t0 - t_val
    ctrl.training = False
    return ctrl, dict(returns=returns, td=td_mean, wall=wall, curve=curve,
                      transitions=len(ctrl.buf.data), episodes=n_ep)


def episodes_to_convergence(returns, win=10, tol=0.05):
    """First episode after which the moving-average return stays within
    tol (relative) of its final value."""
    r = np.convolve(returns, np.ones(win) / win, mode="valid")
    final = r[-1]
    ok = np.abs(r - final) <= tol * abs(final)
    for i in range(len(r)):
        if ok[i:].all():
            return int(i + win)
    return len(returns)


def test_set(plant, n=20, seed=777):
    """Held-out random faults (all load/network buses, including bus 5)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sc = random_fault(plant, rng, [5, 6, 7, 8, 9, 10, 11, 12], t_on=1.0, t_end=10.0)
        out.append(sc)
    return out


def evaluate(plant, ctrl, scenarios):
    res = {}
    for sc in scenarios:
        if hasattr(ctrl, "training"):
            ctrl.training = False
        log = simulate(plant, ctrl, sc)
        res[sc.name] = metrics(log, t_on=sc.t_on, dur=sc.dur, t_end=sc.t_end)
    return res
