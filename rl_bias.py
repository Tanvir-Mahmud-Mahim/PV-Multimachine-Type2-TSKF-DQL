"""Over-estimation analysis of single vs double Q-learning (SI Section S4).
Bias = Q-hat(s,a) - realised discounted return, computed (i) over all greedy
decisions and (ii) only over state-action pairs visited >= N_MIN times in
training (where the max-operator bias, not the zero initialisation, dominates)."""
import json
import numpy as np
from multiprocessing import Pool
from acpv.model import Plant
from acpv.sim import simulate, standard_scenarios
from acpv.train import train, validation_set

GAMMA, N_MIN = 0.95, 20


def bias(ctrl, plant, scs):
    allb, visb = [], []
    for sc in scs:
        simulate(plant, ctrl, sc)
        rec = [r for r in ctrl.trace["qhat"] if r[2] >= sc.t_on]
        Rs = [r[1] for r in rec]
        for k, (q, R, t, nvis) in enumerate(rec):
            if R is None:
                break
            G, disc = 0.0, 1.0
            for Rj in Rs[k:]:
                if Rj is None:
                    break
                G += disc * Rj
                disc *= GAMMA
            allb.append(q - G)
            if nvis >= N_MIN:
                visb.append(q - G)
    return float(np.mean(allb)), (float(np.mean(visb)) if visb else np.nan), len(visb) / max(len(allb), 1)


def job(args):
    learner, seed = args
    plant = Plant()
    sc = standard_scenarios(plant)
    ctrl, info = train(seed, plant=plant, learner=learner)
    b_all, b_vis, frac = bias(ctrl, plant, validation_set(plant) + [sc["S1"], sc["S2"]])
    return dict(learner=learner, seed=seed, bias_all=b_all, bias_visited=b_vis, frac_visited=frac)


if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, [(l, s) for l in ("single", "double") for s in range(10)])
    json.dump(res, open("results/bias.json", "w"), indent=1)
    for l in ("single", "double"):
        r = [x for x in res if x["learner"] == l]
        print(l, "all: %.3f±%.3f" % (np.mean([x["bias_all"] for x in r]), np.std([x["bias_all"] for x in r])),
              "visited: %.3f±%.3f" % (np.nanmean([x["bias_visited"] for x in r]), np.nanstd([x["bias_visited"] for x in r])),
              "frac visited %.2f" % np.mean([x["frac_visited"] for x in r]))
