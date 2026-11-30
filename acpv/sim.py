"""Closed-loop simulation driver with zero-order-hold controller updates."""
import numpy as np

from .model import Plant, rk4_segment, outputs, deriv, NG

DT = 2.5e-4          # integration step (s)
TS = 0.01            # controller sampling period (s)
NSUB = int(round(TS / DT))
FAULT_BUS = 5        # grid bus at which faults are applied
KP_DC, KI_DC = 0.05, 0.25   # inner DC-link voltage regulator (acts on psi_p)


class Scenario:
    """Fault scenario: shunt admittance yf at `bus` between t_on and t_on+dur."""

    def __init__(self, name, yf, bus=FAULT_BUS, t_on=1.0, dur=0.35, t_end=10.0):
        self.name, self.yf, self.bus = name, yf, bus
        self.t_on, self.dur, self.t_end = t_on, dur, t_end


def retained_voltage_admittance(plant, target, bus=FAULT_BUS):
    """Pure-reactive fault admittance giving |V_bus| = target at fault inception
    (internal machine EMFs frozen at their pre-fault values)."""
    from .network import kron_reduce
    lo, hi = 1e-3, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        Y = plant.yaug({bus: -1j * mid})
        Ig = np.zeros(Y.shape[0], dtype=complex)
        x = plant.x0
        for i, b in enumerate(plant.lf["gen_buses"]):
            Ep = (x[5 * i + 3] + 1j * x[5 * i + 2]) * np.exp(1j * (x[5 * i] - np.pi / 2))
            Ig[b - 1] = Ep / (1j * plant.gp[i, 4])
        o = 5 * plant.ng
        Ig[plant.lf["pv_bus"] - 1] = x[o + 4] + 1j * x[o + 5]
        V = np.linalg.solve(Y, Ig)
        if abs(V[bus - 1]) > target:
            lo = mid
        else:
            hi = mid
    return -1j * np.sqrt(lo * hi)


def standard_scenarios(plant):
    return {
        "S1": Scenario("S1", -1j * 1e4),                                  # bolted, 0 pu retained
        "S2": Scenario("S2", retained_voltage_admittance(plant, 0.7)),     # 0.7 pu retained
    }


def simulate(plant, controller, sc, record=True, zfault=None):
    """Run one closed-loop simulation. `controller` maps a measurement dict
    to the incremental input vector du (len NG+2) and may learn online."""
    x = plant.x0.copy()
    Zpre = plant.Zpre
    Zf = plant.zred({sc.bus: sc.yf}) if zfault is None else zfault
    nsteps = int(round(sc.t_end / TS))
    ng = plant.ng
    log = {k: [] for k in ("t", "dw", "vt", "v4", "u", "pe")} if record else None
    if controller is not None:
        controller.reset()
    u = plant.u0.copy()
    vdc_ref = plant.x0[5 * ng + 1]
    dc_int = 0.0
    for k in range(nsteps):
        t = k * TS
        faulted = sc.t_on <= t < sc.t_on + sc.dur
        Z = Zf if faulted else Zpre
        vt, v4, pe = outputs(x, u, Z, plant.gp, ng)
        meas = dict(t=t, dw=x[1:5 * ng:5].copy(), vt=vt, v4=v4,
                    H=plant.gp[:, 0], faulted=faulted, x=x)
        du = controller.act(meas) if controller is not None else np.zeros(ng + 2)
        # inner DC-link voltage regulator (common to all controllers)
        evdc = x[5 * ng + 1] - vdc_ref
        dc_int += evdc * TS
        u = plant.u0 + du
        u[ng + 1] += KP_DC * evdc + KI_DC * dc_int
        u[ng] = min(max(u[ng], 0.05), 1.0)            # modulation index limits
        if record:
            log["t"].append(t); log["dw"].append(meas["dw"]); log["vt"].append(vt)
            log["v4"].append(v4); log["u"].append(du.copy()); log["pe"].append(pe)
        x = rk4_segment(x, u, plant.Vref, plant.Pm, Z, plant.gp, plant.pp,
                        ng, plant.sat_on, NSUB, DT)
        if not np.all(np.isfinite(x)) or np.max(np.abs(x[1:5 * ng:5])) > 0.2:
            # loss of synchronism / numerical blow-up: stop and flag
            if record:
                log["unstable"] = True
            break
    if record:
        for kk in ("t", "dw", "vt", "v4", "u", "pe"):
            log[kk] = np.array(log[kk])
        log.setdefault("unstable", False)
        log["H"] = plant.gp[:, 0].copy()
    return log
