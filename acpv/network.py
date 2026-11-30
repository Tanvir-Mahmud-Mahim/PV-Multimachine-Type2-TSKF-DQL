"""Network data, Newton-Raphson load flow and Kron reduction for the
12-bus PV-farm-coupled multimachine testbed (Appendix B of the manuscript).

All quantities are per unit on a 100 MVA base. Bus numbers in the data
tables are 1-based; arrays are 0-based internally.
"""
import numpy as np

BASE_MVA = 100.0

# --- Table 7: line data  (from, to, R, X, B/2) -------------------------------
LINES_12 = np.array([
    [1, 7, 0.0, 0.05, 0.0],
    [2, 9, 0.0, 0.05, 0.0],
    [3, 10, 0.0, 0.05, 0.0],
    [4, 11, 0.0, 0.05, 0.0],
    [11, 12, 0.018, 0.1167, 0.0175],
    [11, 5, 0.009, 0.10, 0.035],
    [5, 10, 0.009, 0.1167, 0.035],
    [10, 6, 0.009, 0.135, 0.035],
    [6, 9, 0.009, 0.1075, 0.035],
    [9, 8, 0.009, 0.11, 0.049],
    [8, 7, 0.0, 0.1333, 0.035],
    [7, 5, 0.009, 0.1333, 0.035],
])

# --- Table 6: generation and load (MW, MVAr) ---------------------------------
# bus: (PG, PL, QL)
LOADS_12 = {5: (110.0, 80.0), 6: (52.5, 25.0), 8: (80.0, 40.0), 12: (10.0, 5.0)}
PGEN_12 = {1: None, 2: 105.0, 3: 50.0}        # bus 1 is the slack bus
PPV_12 = 60.0                                 # PV farm at bus 4, unity power factor
VSET_12 = {1: 1.04, 2: 1.025, 3: 1.025}       # generator voltage set-points


def ybus(nbus, lines, shunts=None):
    """Build the bus admittance matrix from (from, to, R, X, B/2) rows."""
    Y = np.zeros((nbus, nbus), dtype=complex)
    for f, t, r, x, bh in lines:
        f, t = int(f) - 1, int(t) - 1
        y = 1.0 / complex(r, x)
        Y[f, f] += y + 1j * bh
        Y[t, t] += y + 1j * bh
        Y[f, t] -= y
        Y[t, f] -= y
    if shunts:
        for b, ysh in shunts.items():
            Y[b - 1, b - 1] += ysh
    return Y


def newton_raphson(Y, slack, pv_buses, vset, P, Q, tol=1e-10, itmax=50):
    """Polar Newton-Raphson load flow.

    P, Q : net injections (generation minus load) in pu, length nbus.
    Returns complex bus voltages.
    """
    n = Y.shape[0]
    V = np.ones(n)
    th = np.zeros(n)
    V[slack - 1] = vset[slack]
    for b in pv_buses:
        V[b - 1] = vset[b]
    pq = [i for i in range(n) if i != slack - 1 and (i + 1) not in pv_buses]
    pvq = [i for i in range(n) if i != slack - 1]
    G, B = Y.real, Y.imag
    for _ in range(itmax):
        Vc = V * np.exp(1j * th)
        S = Vc * np.conj(Y @ Vc)
        dP = P[pvq] - S.real[pvq]
        dQ = Q[pq] - S.imag[pq]
        mis = np.concatenate([dP, dQ])
        if np.max(np.abs(mis)) < tol:
            return Vc
        # numerical Jacobian (small system, accuracy is ample)
        x0 = np.concatenate([th[pvq], V[pq]])

        def F(x):
            th2, V2 = th.copy(), V.copy()
            th2[pvq] = x[:len(pvq)]
            V2[pq] = x[len(pvq):]
            Vc2 = V2 * np.exp(1j * th2)
            S2 = Vc2 * np.conj(Y @ Vc2)
            return np.concatenate([S2.real[pvq], S2.imag[pq]])
        J = np.zeros((len(x0), len(x0)))
        f0 = F(x0)
        h = 1e-7
        for k in range(len(x0)):
            xk = x0.copy()
            xk[k] += h
            J[:, k] = (F(xk) - f0) / h
        dx = np.linalg.solve(J, mis)
        x0 = x0 + dx
        th[pvq] = x0[:len(pvq)]
        V[pq] = x0[len(pvq):]
    raise RuntimeError("load flow did not converge")


def kron_reduce(Y, keep):
    """Kron-reduce Y onto the buses in `keep` (0-based)."""
    n = Y.shape[0]
    elim = [i for i in range(n) if i not in keep]
    Ykk = Y[np.ix_(keep, keep)]
    Yke = Y[np.ix_(keep, elim)]
    Yek = Y[np.ix_(elim, keep)]
    Yee = Y[np.ix_(elim, elim)]
    return Ykk - Yke @ np.linalg.solve(Yee, Yek)


def solve_12bus():
    """Run the load flow of the 12-bus testbed and return a dict with results."""
    n = 12
    Y = ybus(n, LINES_12)
    P = np.zeros(n)
    Q = np.zeros(n)
    for b, (pl, ql) in LOADS_12.items():
        P[b - 1] -= pl / BASE_MVA
        Q[b - 1] -= ql / BASE_MVA
    for b, pg in PGEN_12.items():
        if pg is not None:
            P[b - 1] += pg / BASE_MVA
    P[4 - 1] += PPV_12 / BASE_MVA
    V = newton_raphson(Y, 1, [2, 3], VSET_12, P, Q)
    S = V * np.conj(Y @ V)
    # constant-impedance load admittances at the solved voltages
    yload = {b: (pl - 1j * ql) / BASE_MVA / abs(V[b - 1]) ** 2
             for b, (pl, ql) in LOADS_12.items()}
    Sgen = S.copy()
    for b, (pl, ql) in LOADS_12.items():
        Sgen[b - 1] += (pl + 1j * ql) / BASE_MVA
    return dict(Y=Y, V=V, S=S, Sgen=Sgen, yload=yload, n=n,
                gen_buses=[1, 2, 3], pv_bus=4, lines=LINES_12)


if __name__ == "__main__":
    r = solve_12bus()
    np.set_printoptions(precision=4, suppress=True)
    print("|V| :", np.abs(r["V"]))
    print("ang :", np.degrees(np.angle(r["V"])))
    print("Sgen (buses 1-4):", r["Sgen"][:4] * BASE_MVA)
