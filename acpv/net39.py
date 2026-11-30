"""IEEE 39-bus (New England) scalability testbed.

Network and load-flow data: MATPOWER case39 as distributed with PYPOWER.
A 300 MW PV farm (same per-unit design as the 12-bus PV farm, scaled by
rating) is connected at bus 16. Generator dynamic data are generic
(identical on each machine's own rating, S = Pg/0.9): H = 4 s, xd = 1.8,
xq = 1.7, x'd = x'q = 0.3, T'd0 = 6 s, T'q0 = 0.5 s, D = 2 pu, IEEE ST1-type
exciter KA = 50, TA = 0.05 s. These are typical values, not the original
dataset of the benchmark, and are used only for the scalability study.
"""
import numpy as np

from .model import default_pv_params, H, D, XD, XQ, XDP, TD0, TQ0, KA, TA, EMAX, EMIN
from .model import P_XPF, P_RPF, P_BPF, P_XP, P_RP, P_XDC, P_BDC

PV_BUS = 16
P_PV_MW = 300.0


def solve_39bus():
    from pypower.api import case39, runpf, ppoption
    from pypower.makeYbus import makeYbus
    from pypower.ext2int import ext2int
    ppc = case39()
    # PV farm as a unity-power-factor injection at bus 16 (negative load)
    bi = int(np.flatnonzero(ppc["bus"][:, 0] == PV_BUS)[0])
    ppc["bus"][bi, 2] -= P_PV_MW
    res, ok = runpf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))
    if not ok:
        raise RuntimeError("case39 load flow failed")
    res_i = ext2int(res)
    base = res_i["baseMVA"]
    bus, gen, branch = res_i["bus"], res_i["gen"], res_i["branch"]
    n = bus.shape[0]
    # remove bus shunts from Ybus build: they are added back as constant admittances
    Ybus, _, _ = makeYbus(base, bus, branch)
    Y = np.asarray(Ybus.todense())
    V = bus[:, 7] * np.exp(1j * np.radians(bus[:, 8]))
    S = V * np.conj(Y @ V)
    # constant-impedance loads (PV injection removed from the load)
    yload = {}
    for k in range(n):
        pl = bus[k, 2] + (P_PV_MW if int(bus[k, 0]) + 1 == PV_BUS else 0.0)
        ql = bus[k, 3]
        if abs(pl) > 0 or abs(ql) > 0:
            yload[k + 1] = (pl - 1j * ql) / base / abs(V[k]) ** 2
    gen_buses = [int(g) + 1 for g in gen[:, 0]]
    Sgen = np.zeros(n, dtype=complex)
    for g in gen:
        Sgen[int(g[0])] += (g[1] + 1j * g[2]) / base
    pvk = PV_BUS - 1
    Sgen[pvk] = P_PV_MW / base
    return dict(Ybase=Y, V=V, S=S, Sgen=Sgen, yload=yload, n=n,
                gen_buses=gen_buses, pv_bus=PV_BUS, lines=None,
                Pg_MW=gen[:, 1].copy())


def gen_params_39(lf):
    ng = len(lf["gen_buses"])
    g = np.zeros((ng, 11))
    Sm = np.maximum(lf["Pg_MW"] / 0.9, 100.0) / 100.0     # machine rating (pu of 100 MVA)
    g[:, H] = 4.0 * Sm
    g[:, D] = 2.0 * Sm
    g[:, XD] = 1.8 / Sm
    g[:, XQ] = 1.7 / Sm
    g[:, XDP] = 0.3 / Sm
    g[:, TD0] = 6.0
    g[:, TQ0] = 0.5
    g[:, KA] = 50.0
    g[:, TA] = 0.05
    g[:, EMAX] = 5.0
    g[:, EMIN] = -5.0
    return g


def pv_params_39():
    p = default_pv_params()
    s = (P_PV_MW / 100.0) / 0.6                           # rating scale vs 12-bus PV farm
    for k in (P_XPF, P_RPF, P_XP, P_RP, P_XDC):
        p[k] /= s
    for k in (P_BPF, P_BDC):
        p[k] *= s
    return p
