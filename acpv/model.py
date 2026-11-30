"""Dynamic model of the PV-farm-coupled multimachine network.

Synchronous generators: two-axis (flux-decay) model with an IEEE ST1-type
static exciter, i.e. the five states [delta, dw, e'q, e'd, Efd] of Table 2.
PV farm: aggregated single-diode array, boost stage, DC link, average-model
VSI, LC filter and coupling inductor (eight states of Table 2).
Network: quasi-static phasors in the synchronous frame, reduced to the four
current-injection buses (Kron reduction).

Integration: fixed-step RK4 (dt = 0.25 ms) with zero-order-hold control
inputs updated every Ts = 10 ms.
"""
import numpy as np
from numba import njit

from .network import solve_12bus, ybus, kron_reduce

W0 = 2 * np.pi * 50.0          # base angular speed (rad/s), 50 Hz system
NG = 3                         # synchronous generators
NS = 5 * NG + 8                # total number of states

# generator parameter columns
H, D, XD, XQ, XDP, TD0, TQ0, KA, TA, EMAX, EMIN = range(11)
# PV parameter columns
P_XPF, P_RPF, P_BPF, P_XP, P_RP, P_XDC, P_BDC, P_IPH, P_I0, P_A, P_RS, P_DUTY = range(12)


def default_gen_params(n=NG):
    """Generator and exciter data (system base). xd, xq from Appendix A."""
    g = np.zeros((n, 11))
    g[:, H] = [5.0, 4.0, 3.5][:n] if n == 3 else 4.0
    g[:, D] = 2.0
    g[:, XD] = 1.30
    g[:, XQ] = 0.47
    g[:, XDP] = 0.30
    g[:, TD0] = 6.0
    g[:, TQ0] = 0.50
    g[:, KA] = 50.0
    g[:, TA] = 0.05
    g[:, EMAX] = 5.0
    g[:, EMIN] = -5.0
    return g


def default_pv_params():
    p = np.zeros(12)
    p[P_XPF] = 0.20   # L_pf (reactance, pu)        Appendix A
    p[P_RPF] = 0.10   # R_pf                        Appendix A
    p[P_BPF] = 0.20   # C_pf (susceptance, pu)      Appendix A
    p[P_XP] = 0.20    # L_p                         Appendix A
    p[P_RP] = 0.10    # R_p                         Appendix A
    p[P_XDC] = 0.10   # L_dc (boost inductor)
    p[P_BDC] = 1.00   # C_dcp                       Appendix A
    p[P_A] = 0.05     # aggregated n*k*T/q*Ns (pu)
    p[P_RS] = 0.0     # aggregated series resistance
    return p


@njit(cache=True)
def _sat(e, on):
    """Open-circuit saturation function S(E) with S(1.0)=0.1, S(1.2)=0.3."""
    if on == 0:
        return 0.0
    return 0.1 * np.exp(5.493 * (e - 1.0))


@njit(cache=True)
def _network(x, u, Zred, gp, ng):
    """Solve the network. Returns gen currents (dq), terminal voltages,
    PV-bus voltage and electrical power."""
    nb = ng + 1
    I = np.zeros(nb, dtype=np.complex128)
    Ep = np.zeros(ng, dtype=np.complex128)
    for i in range(ng):
        d = x[5 * i]
        rot = np.exp(1j * (d - np.pi / 2))
        Ep[i] = (x[5 * i + 3] + 1j * x[5 * i + 2]) * rot
        I[i] = Ep[i] / (1j * gp[i, XDP])
    o = 5 * ng
    I[ng] = x[o + 4] + 1j * x[o + 5]                  # PV coupling current
    V = Zred @ I
    idq = np.zeros(ng, dtype=np.complex128)
    Pe = np.zeros(ng)
    Vt = np.zeros(ng)
    for i in range(ng):
        Ig = (Ep[i] - V[i]) / (1j * gp[i, XDP])
        rot = np.exp(-1j * (x[5 * i] - np.pi / 2))
        idq[i] = Ig * rot
        Pe[i] = (Ep[i] * np.conj(Ig)).real
        Vt[i] = abs(V[i])
    return idq, Vt, V[ng], Pe


@njit(cache=True)
def deriv(x, u, Vref, Pm, Zred, gp, pp, ng, sat_on):
    dx = np.zeros_like(x)
    idq, Vt, V4, Pe = _network(x, u, Zred, gp, ng)
    for i in range(ng):
        k = 5 * i
        dw, eq, ed, efd = x[k + 1], x[k + 2], x[k + 3], x[k + 4]
        id_, iq = idq[i].real, idq[i].imag
        dx[k] = W0 * dw
        dx[k + 1] = (Pm[i] - Pe[i] - gp[i, D] * dw) / (2.0 * gp[i, H])
        dx[k + 2] = (efd - eq * (1.0 + _sat(eq, sat_on))
                     - (gp[i, XD] - gp[i, XDP]) * id_) / gp[i, TD0]
        dx[k + 3] = (-ed + (gp[i, XQ] - gp[i, XDP]) * iq) / gp[i, TQ0]
        defd = (gp[i, KA] * (Vref[i] + u[i] - Vt[i]) - efd) / gp[i, TA]
        # anti-windup field-voltage limiter
        if (efd >= gp[i, EMAX] and defd > 0) or (efd <= gp[i, EMIN] and defd < 0):
            defd = 0.0
        dx[k + 4] = defd
    o = 5 * ng
    ipv, vdc = x[o], x[o + 1]
    ipf = x[o + 2] + 1j * x[o + 3]
    ip = x[o + 4] + 1j * x[o + 5]
    vcp = x[o + 6] + 1j * x[o + 7]
    m, psi = u[ng], u[ng + 1]
    # inverter angle referred to the PCC voltage angle (ideal grid synchronisation)
    th4 = np.angle(V4)
    vinv = m * vdc * np.exp(1j * (psi + th4))
    # PV array (explicit inverse of the single-diode characteristic)
    arg = (pp[P_IPH] - ipv) / pp[P_I0] + 1.0
    if arg < 1e-12:
        arg = 1e-12
    vpv = pp[P_A] * np.log(arg) - ipv * pp[P_RS]
    duty = pp[P_DUTY]
    pinv = (vinv * np.conj(ipf)).real
    dx[o] = W0 / pp[P_XDC] * (vpv - (1.0 - duty) * vdc)
    dx[o + 1] = W0 / pp[P_BDC] * ((1.0 - duty) * ipv - pinv / max(vdc, 1e-3))
    dipf = W0 / pp[P_XPF] * (vinv - pp[P_RPF] * ipf - vcp) - 1j * W0 * ipf
    dvcp = W0 / pp[P_BPF] * (ipf - ip) - 1j * W0 * vcp
    dip = W0 / pp[P_XP] * (vcp - pp[P_RP] * ip - V4) - 1j * W0 * ip
    dx[o + 2], dx[o + 3] = dipf.real, dipf.imag
    dx[o + 4], dx[o + 5] = dip.real, dip.imag
    dx[o + 6], dx[o + 7] = dvcp.real, dvcp.imag
    return dx


@njit(cache=True)
def rk4_segment(x, u, Vref, Pm, Zred, gp, pp, ng, sat_on, nsub, dt):
    for _ in range(nsub):
        k1 = deriv(x, u, Vref, Pm, Zred, gp, pp, ng, sat_on)
        k2 = deriv(x + 0.5 * dt * k1, u, Vref, Pm, Zred, gp, pp, ng, sat_on)
        k3 = deriv(x + 0.5 * dt * k2, u, Vref, Pm, Zred, gp, pp, ng, sat_on)
        k4 = deriv(x + dt * k3, u, Vref, Pm, Zred, gp, pp, ng, sat_on)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@njit(cache=True)
def outputs(x, u, Zred, gp, ng):
    idq, Vt, V4, Pe = _network(x, u, Zred, gp, ng)
    return Vt, abs(V4), Pe


# -----------------------------------------------------------------------------
class Plant:
    """Builds initial conditions and reduced network matrices."""

    def __init__(self, sat_on=False, gp=None, pp=None, lf=None):
        self.lf = lf if lf is not None else solve_12bus()
        self.gp = default_gen_params() if gp is None else gp
        self.pp = default_pv_params() if pp is None else pp
        self.ng = len(self.lf["gen_buses"])
        self.sat_on = 1 if sat_on else 0
        self._init_state()
        self.Zpre = self.zred()

    # network ------------------------------------------------------------------
    def yaug(self, extra_shunts=None):
        lf = self.lf
        sh = {b: y for b, y in lf["yload"].items()}
        for i, b in enumerate(lf["gen_buses"]):
            sh[b] = sh.get(b, 0) + 1.0 / (1j * self.gp[i, XDP])
        if extra_shunts:
            for b, y in extra_shunts.items():
                sh[b] = sh.get(b, 0) + y
        if lf.get("Ybase") is not None:          # tap-aware network matrix (39-bus)
            Y = lf["Ybase"].copy()
            for b, y in sh.items():
                Y[b - 1, b - 1] += y
            return Y
        return ybus(lf["n"], lf["lines"], sh)

    def zred(self, extra_shunts=None):
        keep = [b - 1 for b in self.lf["gen_buses"]] + [self.lf["pv_bus"] - 1]
        Yr = kron_reduce(self.yaug(extra_shunts), keep)
        return np.ascontiguousarray(np.linalg.inv(Yr))

    # initial conditions ---------------------------------------------------------
    def _init_state(self):
        lf, gp, pp, ng = self.lf, self.gp, self.pp, self.ng
        x = np.zeros(5 * ng + 8)
        self.Vref = np.zeros(ng)
        self.Pm = np.zeros(ng)
        for i, b in enumerate(lf["gen_buses"]):
            V = lf["V"][b - 1]
            S = lf["Sgen"][b - 1]
            I = np.conj(S / V)
            # q-axis position from E_Q = V + j xq I
            EQ = V + 1j * gp[i, XQ] * I
            d = np.angle(EQ)
            rot = np.exp(-1j * (d - np.pi / 2))
            Vdq, Idq = V * rot, I * rot
            Ep = Vdq + 1j * gp[i, XDP] * Idq          # E'd + jE'q
            eq, ed = Ep.imag, Ep.real
            efd = eq * (1 + float(_sat(eq, self.sat_on))) + (gp[i, XD] - gp[i, XDP]) * Idq.real
            x[5 * i:5 * i + 5] = [d, 0.0, eq, ed, efd]
            self.Vref[i] = abs(V) + efd / gp[i, KA]
            self.Pm[i] = S.real
        # PV farm
        o = 5 * ng
        V4 = lf["V"][lf["pv_bus"] - 1]
        S4 = lf["Sgen"][lf["pv_bus"] - 1]
        ip = np.conj(S4 / V4)
        vcp = V4 + (pp[P_RP] + 1j * pp[P_XP]) * ip
        ipf = ip + 1j * pp[P_BPF] * vcp
        vinv = vcp + (pp[P_RPF] + 1j * pp[P_XPF]) * ipf
        pinv = (vinv * np.conj(ipf)).real
        vpv0, vdc0 = 0.80, 2.0
        ipv0 = pinv / vpv0
        pp[P_DUTY] = 1.0 - vpv0 / vdc0
        pp[P_IPH] = 1.07 * ipv0
        pp[P_I0] = (pp[P_IPH] - ipv0) / (np.exp(vpv0 / pp[P_A]) - 1.0)
        self.m0 = abs(vinv) / vdc0
        self.psi0 = np.angle(vinv) - np.angle(V4)
        x[o:o + 8] = [ipv0, vdc0, ipf.real, ipf.imag, ip.real, ip.imag, vcp.real, vcp.imag]
        self.x0 = x
        self.u0 = np.concatenate([np.zeros(ng), [self.m0, self.psi0]])

    def residual(self):
        return deriv(self.x0, self.u0, self.Vref, self.Pm, self.Zpre,
                     self.gp, self.pp, self.ng, self.sat_on)


if __name__ == "__main__":
    pl = Plant()
    r = pl.residual()
    print("max |dx/dt| at t=0:", np.max(np.abs(r)))
    print("x0:", np.round(pl.x0, 4))
    print("m0, psi0:", pl.m0, pl.psi0, " Vref:", pl.Vref, " Pm:", pl.Pm)
