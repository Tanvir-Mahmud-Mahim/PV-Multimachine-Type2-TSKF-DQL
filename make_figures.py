"""Regenerate every figure and table of the revised manuscript and SI from
results/exp12.json, results/logs12.npz and results/exp39.json."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
                     "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "font.family": "serif", "mathtext.fontset": "stix",
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.4})
COL = {"open-loop": "#8c8c8c", "PID": "#d62728", "MPC": "#ff7f0e",
       "T2-fixed": "#1f77b4", "T2-DQL": "#2ca02c", "T1-DQL": "#9467bd",
       "T2-QL": "#8c564b", "T1-fixed": "#17becf"}
LS = {"open-loop": ":", "PID": "-.", "MPC": "--", "T2-fixed": "-", "T2-DQL": "-"}
LBL = {"open-loop": "No control", "PID": "PID", "MPC": "MPC",
       "T2-fixed": "Type-2-TSKF (nominal weights)", "T2-DQL": "Type-2-TSKF + DQL (proposed)",
       "T1-DQL": "Type-1 TSKF + DQL", "T2-QL": "Type-2-TSKF + single Q-learning",
       "T1-fixed": "Type-1 TSKF (nominal)"}
OUT = os.environ.get("FIGDIR", "figures/")   # output folder for the figures


def load():
    d = json.load(open("results/exp12.json"))
    L = np.load("results/logs12.npz", allow_pickle=True)
    logs = {k.replace("__", "|"): L[k].item() for k in L.files}
    return d, logs


def top_legend(fig, ax, ncol=4, y=1.0):
    """One legend for the whole figure, placed above the panels so that it
    never covers a curve."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=10)


def fig_schemes(logs):
    fig, ax = plt.subplots(3, 3, figsize=(10.5, 8.0), sharex=True)
    titles = {"exc": "(a) excitation control only", "pv": "(b) PV inverter control only",
              "both": "(c) excitation + PV inverter control"}
    ol = logs["open-loop|S1"]
    for j, sch in enumerate(("exc", "pv", "both")):
        for i in range(3):
            a = ax[i, j]
            a.plot(ol["t"], ol["dw"][:, i] * 1e3, LS["open-loop"], color=COL["open-loop"], label=LBL["open-loop"])
            for name in ("PID", "MPC", "T2-fixed"):
                lg = logs[f"scheme-{sch}|{name}|S1"]
                a.plot(lg["t"], lg["dw"][:, i] * 1e3, LS[name], color=COL[name], label=LBL[name])
            if i == 0:
                a.set_title(titles[sch])
            if j == 0:
                a.set_ylabel(r"$\Delta\omega_{%d}$ ($10^{-3}$ pu)" % (i + 1))
            if i == 2:
                a.set_xlabel("Time (s)")
            a.set_xlim(0, 10)
    top_legend(fig, ax[0, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT + "fig_speed_schemes.pdf")
    plt.close(fig)


def fig_vt(logs):
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.8), sharex=True)
    for r, s in enumerate(("S1", "S2")):
        for i in range(3):
            a = ax[r, i]
            for name in ("open-loop", "PID", "MPC", "T2-DQL"):
                lg = logs[f"{name}|{s}"]
                a.plot(lg["t"], lg["vt"][:, i] - lg["vt"][0, i], LS.get(name, "-"),
                       color=COL[name], label=LBL[name])
            a.set_title(f"({'ab'[r]}{'i' * (i + 1)}) $G_{i + 1}$, fault {s}")
            if i == 0:
                a.set_ylabel(r"$\Delta V_{t}$ (pu)")
            if r == 1:
                a.set_xlabel("Time (s)")
            a.set_xlim(0, 10)
    top_legend(fig, ax[0, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT + "fig_vt.pdf")
    plt.close(fig)


def fig_vpv(logs):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for r, s in enumerate(("S1", "S2")):
        a = ax[r]
        for name in ("open-loop", "PID", "MPC", "T2-DQL"):
            lg = logs[f"{name}|{s}"]
            a.plot(lg["t"], lg["v4"], LS.get(name, "-"), color=COL[name], label=LBL[name])
        a.set_title(f"({'ab'[r]}) PV-farm terminal voltage, fault {s}")
        a.set_xlabel("Time (s)")
        a.set_ylabel(r"$|V_{4}|$ (pu)")
        a.set_xlim(0, 10)
    top_legend(fig, ax[0])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT + "fig_vpv.pdf")
    plt.close(fig)


def fig_adaptation(logs):
    tr = logs["T2-DQL-trace|S1"]
    t = logs["T2-DQL|S1"]["t"]
    n = min(len(t), len(tr["a"]))
    t = t[:n]
    mu = np.array(list(tr["mu"]), dtype=float)[:n]
    a = np.array(tr["a"], dtype=int)[:n]
    wg = np.array(list(tr["wg"]), dtype=float)[:n]
    assert np.allclose(wg[:, 0], wg[:, 2])        # the actions keep w_N = w_P
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5))
    ax[0].fill_between(t, mu[:, 0], mu[:, 1], color="#9ecae1", label="uncertainty band")
    ax[0].plot(t, mu[:, 0], color="#08519c", lw=1, label=r"lower grade $\underline{\mu}_Z(s_1)$")
    ax[0].plot(t, mu[:, 1], color="#3182bd", lw=1, ls="--", label=r"upper grade $\overline{\mu}_Z(s_1)$")
    ax[0].set_title("(a) type-2 membership of set Z")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("membership grade")
    ax[0].set_ylim(-0.02, 1.05)
    ax[0].legend(fontsize=8, loc="lower right", framealpha=1.0)
    ax[1].scatter(t, a, s=4, c=a, cmap="viridis", vmin=0, vmax=4)
    ax[1].set_yticks(range(5))
    ax[1].set_yticklabels([f"$a_{k}$" for k in range(5)])
    ax[1].set_ylim(-0.5, 4.5)
    ax[1].set_title("(b) action selected by the agent")
    ax[1].set_xlabel("Time (s)")
    ax[2].plot(t, wg[:, 0], lw=1.1, color="#1f77b4", label="$w_N = w_P$")
    ax[2].plot(t, wg[:, 1], lw=1.1, color="#ff7f0e", ls="--", label="$w_Z$")
    ax[2].set_ylim(0.4, 1.5)
    ax[2].set_title("(c) rule-group weights")
    ax[2].set_xlabel("Time (s)")
    ax[2].legend(fontsize=9, loc="upper center", ncol=2, framealpha=1.0)
    for x in ax:
        x.axvspan(1.0, 1.35, color="0.85", zorder=0)
        x.set_xlim(0, 10)
    fig.tight_layout()
    fig.savefig(OUT + "fig_adaptation.pdf")
    plt.close(fig)


def rl_table(d):
    out = {}
    for r in d["rl"]:
        out.setdefault(r["variant"], []).append(r)
    return out


def fig_learning(d):
    R = rl_table(d)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7), gridspec_kw=dict(width_ratios=[1.1, 0.85, 1.25]))
    top = 0.0
    for v in ("T2-DQL", "T1-DQL", "T2-QL"):
        C = np.array([[c[1] for c in r["curve"]] for r in R[v]]) * 1e4
        ep = [c[0] for c in R[v][0]["curve"]]
        m, s = C.mean(0), C.std(0)
        ax[0].plot(ep, m, color=COL[v], label=LBL[v])
        ax[0].fill_between(ep, m - s, m + s, color=COL[v], alpha=0.15)
        top = max(top, float((m + s).max()))
    lo = ax[0].get_ylim()[0]
    ax[0].set_ylim(lo, top + 0.55 * (top - lo))     # free space at the top for the legend
    ax[0].set_yticks([y for y in ax[0].get_yticks() if lo <= y <= top])
    ax[0].set_xlabel("Training episode")
    ax[0].set_ylabel(r"validation ISE ($10^{-4}$)")
    ax[0].set_title("(a) learning curves (10 seeds)")
    ax[0].legend(fontsize=8, loc="upper center", framealpha=1.0)
    B = json.load(open("results/bias.json"))
    xs = np.arange(2)
    for k, (lr, col) in enumerate((("single", COL["T2-QL"]), ("double", COL["T2-DQL"]))):
        L = [b for b in B if b["learner"] == lr]
        m = [np.mean([b["bias_all"] for b in L]), np.mean([b["bias_visited"] for b in L])]
        e = [np.std([b["bias_all"] for b in L], ddof=1), np.std([b["bias_visited"] for b in L], ddof=1)]
        ax[1].bar(xs + (k - 0.5) * 0.38, m, 0.38, yerr=e, capsize=3, color=col,
                  label=("single Q" if lr == "single" else "double Q"))
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(["all decisions", "pairs visited\n$\\geq$20 times"], fontsize=9)
    ax[1].set_ylabel(r"$\hat Q - G$ (mean)")
    ax[1].set_title("(b) value bias (10 seeds)")
    ax[1].set_ylim(-1.15, 1.12)
    ax[1].set_yticks(np.arange(-1.0, 0.76, 0.25))
    ax[1].legend(fontsize=9, loc="upper right", ncol=2)
    ax[1].axhline(0, color="k", lw=0.8)
    det = d["deterministic"]
    keys = [k for k in det["PID"] if k not in ("S1", "S2")]
    fx = np.array([det["T2-fixed"][k]["ISE"] for k in keys])
    gm = lambda v: float(np.exp(np.mean(np.log(np.asarray(v) / fx))))
    names = ["T1-fixed", "T2-DQL", "T1-DQL", "T2-QL", "T2-DQL-quad", "T2-DQL-quadU"]
    vals, errs = [], []
    for nm in names:
        if nm in det:
            vals.append(gm([det[nm][k]["ISE"] for k in keys])); errs.append(0.0)
        else:
            per = [gm([r["eval"][k]["ISE"] for k in keys]) for r in R[nm]]
            vals.append(np.mean(per)); errs.append(np.std(per, ddof=1))
    cols = [COL.get(n, "#7f7f7f") for n in names]
    yl = ["Type-1 sets", "Type-2 + DQL", "Type-1 + DQL", "Type-2 + single Q",
          "DQL, quadratic reward", "DQL, quadratic\nreward + effort"]
    y = np.arange(len(names))[::-1]
    ax[2].barh(y, vals, xerr=errs, capsize=3, color=cols, height=0.65)
    ax[2].axvline(1.0, color="k", lw=0.8)
    ax[2].set_yticks(y)
    ax[2].set_yticklabels(yl, fontsize=9)
    ax[2].set_xlim(0.9, 1.18)
    ax[2].set_xlabel("ISE relative to type-2 nominal")
    ax[2].set_title("(c) variants vs. nominal type-2")
    fig.tight_layout()
    fig.savefig(OUT + "fig_learning.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------
def stats(d):
    """Numbers for Table 4 and the text."""
    det, R = d["deterministic"], rl_table(d)
    rows = {}
    for nm in ("open-loop", "PID", "MPC", "T2-fixed", "T1-fixed"):
        rows[nm] = {s: det[nm][s] for s in ("S1", "S2")}
        tset = [v for k, v in det[nm].items() if k not in ("S1", "S2")]
        rows[nm]["test"] = dict(ISE=(np.mean([v["ISE"] for v in tset]), np.std([v["ISE"] for v in tset])))
    for v, rs in R.items():
        rows[v] = {}
        for s in ("S1", "S2"):
            rows[v][s] = {m: (np.mean([r["eval"][s][m] for r in rs]), np.std([r["eval"][s][m] for r in rs]))
                          for m in ("Ts", "peak", "ISE", "CE")}
        per_seed = [np.mean([x["ISE"] for k, x in r["eval"].items() if k not in ("S1", "S2")]) for r in rs]
        rows[v]["test"] = dict(ISE=(np.mean(per_seed), np.std(per_seed)))
        rows[v]["wall"] = (np.mean([r["wall"] for r in rs]), np.std([r["wall"] for r in rs]))
        rows[v]["transitions"] = int(np.mean([r["transitions"] for r in rs]))
        if "bias" in rs[0]:
            rows[v]["bias"] = (np.mean([r["bias"] for r in rs]), np.std([r["bias"] for r in rs]))
        # convergence: first checkpoint after which validation ISE stays within 5 % of final
        conv = []
        for r in rs:
            c = np.array([x[1] for x in r["curve"]]); ep = [x[0] for x in r["curve"]]
            ok = np.abs(c - c[-1]) <= 0.05 * abs(c[-1])
            conv.append(next(ep[i] for i in range(len(c)) if ok[i:].all()))
        rows[v]["conv"] = (np.mean(conv), np.std(conv))
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    d, logs = load()
    fig_schemes(logs)
    fig_vt(logs)
    fig_vpv(logs)
    fig_adaptation(logs)
    fig_learning(d)
    json.dump(stats(d), open("results/stats12.json", "w"), indent=1, default=float)
    print("figures written")
