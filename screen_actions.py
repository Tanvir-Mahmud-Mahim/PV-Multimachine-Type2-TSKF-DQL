"""Admissibility screen of constant rule-group weights on the tuning faults
(revised manuscript, Section 4.4). Output: results/action_screen.json"""
import json
import numpy as np
import acpv.controllers as C
from acpv.model import Plant
from acpv.sim import simulate
from acpv.tuning import tuning_scenarios
from acpv.train import load_gains


class Const(C.T2TSKFController):
    def __init__(self, g, w):
        super().__init__(g, learner=None)
        self.w = np.array(w)

    def act(self, meas):
        old = C.ACTIONS[0].copy()
        C.ACTIONS[0] = self.w
        try:
            return super().act(meas)
        finally:
            C.ACTIONS[0] = old


if __name__ == "__main__":
    pl = Plant()
    ts = tuning_scenarios(pl)
    g = load_gains("t2")
    out = []
    for wnp in (0.5, 0.75, 1.0, 1.25, 1.5):
        for wz in (0.5, 0.75, 1.0, 1.25, 1.5):
            sat, ptp = 0, 0.0
            for s in ts:
                lg = simulate(pl, Const(g, [wnp, wz, wnp]), s)
                m = lg["t"] >= s.t_on + s.dur + 2.0
                sat += int(np.sum(np.abs(lg["u"][m][:, 4]) >= 0.299))
                ptp = max(ptp, float(np.ptp(lg["v4"][m])))
            out.append(dict(wNP=wnp, wZ=wz, sat_samples=sat, v4_ptp=ptp, admissible=(sat == 0 and ptp < 0.05)))
    json.dump(out, open("results/action_screen.json", "w"), indent=1)
    for r in out:
        print(r)
