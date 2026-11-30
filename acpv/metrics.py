"""Time-domain performance indices (Table 4 of the revised manuscript)."""
import numpy as np

BAND_REL = 0.02      # 2 % settling criterion on the inter-machine oscillation


def metrics(log, t_on=1.0, dur=0.35, t_end=10.0):
    t, dw, u = log["t"], log["dw"], log["u"]
    if log.get("unstable", False):
        return dict(Ts=np.nan, peak=np.nan, ISE=np.nan, CE=np.nan, fcoi=np.nan, vrip=np.nan, stable=False)
    m_on = t >= t_on
    m_post = t >= t_on + dur
    dt = t[1] - t[0]
    amax = np.max(np.abs(dw), axis=1)
    H = log.get("H")
    coi = dw @ H / H.sum() if H is not None else dw.mean(axis=1)
    rel = np.max(np.abs(dw - coi[:, None]), axis=1)      # inter-machine oscillation
    band = BAND_REL * rel[m_post].max()
    out_idx = np.flatnonzero(m_post & (rel > band))
    Ts = (t[out_idx[-1]] + dt - t_on) if len(out_idx) else 0.0
    if len(out_idx) and out_idx[-1] >= len(t) - 2:
        Ts = np.inf                      # not settled within the horizon
    fdev = float(np.max(np.abs(coi[m_post])))
    late = t >= t_end - 4.0
    vrip = float(max(np.ptp(log["v4"][late]), np.max(np.ptp(log["vt"][late], axis=0))))
    peak = float(amax[m_post].max())
    ISE = float(np.sum(dw[m_on] ** 2) * dt)
    CE = float(np.sum(u[m_on] ** 2) * dt)
    return dict(Ts=float(Ts), peak=peak, ISE=ISE, CE=CE, fcoi=fdev, vrip=vrip, stable=True)
