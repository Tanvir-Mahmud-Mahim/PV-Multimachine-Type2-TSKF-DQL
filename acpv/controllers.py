"""Controllers: Type-2 TSKF conditional inference (CI) with a double-Q
weight-scheduling agent (proposed), PID and linear MPC baselines.

Every controller returns the incremental input vector
    du = [u_exc,1, u_exc,2, u_exc,3, d m_p, d psi_p]
which is added to the pre-fault operating point.
"""
import numpy as np

from .sim import TS

U_EXC_MAX = 0.10      # excitation supplementary signal limit (pu)
DM_MAX = 0.30         # modulation-index increment limit
DPSI_MAX = 0.30       # inverter-angle increment limit (rad)

# consequent coefficients and constants of Appendix A (Table 5)
R_I = np.array([0.5, 1.3, 1.2, 1.5])
R_J = np.array([0.2, 0.4, 0.3, 0.5])
R_K = np.array([0.0, 0.8, 0.7, 1.0])
C123 = np.array([2.0, 1.5, 1.2])
D_DEAD = 0.1
G_GAIN = 80.0
ALPHA_ACT = np.array([0.5, 0.35, 0.25])


def clip_du(du, ng):
    du[:ng] = np.clip(du[:ng], -U_EXC_MAX, U_EXC_MAX)
    du[ng] = np.clip(du[ng], -DM_MAX, DM_MAX)
    du[ng + 1] = np.clip(du[ng + 1], -DPSI_MAX, DPSI_MAX)
    return du


class Differentiator:
    """Backward-difference estimates of speed-deviation derivatives
    (one control period apart) for several channels."""

    def __init__(self, nch):
        self.nch = nch
        self.reset()

    def reset(self):
        self.prev = None

    def __call__(self, e):
        if self.prev is None:
            self.prev = (e.copy(), np.zeros(self.nch), np.zeros(self.nch))
        e0, d0, a0 = self.prev
        d1 = (e - e0) / TS
        a1 = (d1 - d0) / TS
        j1 = (a1 - a0) / TS
        self.prev = (e.copy(), d1, a1)
        return d1, a1, j1


# =============================================================================
#  Type-2 TSKF conditional inference (Eqs. 18-28)
# =============================================================================
def memberships(s, type2=True):
    """Lower/upper membership grades of Eq. (22) for a normalised input s."""
    lo = max(0.0, 1.0 - abs(s))
    up = min(1.0, 1.0 - 0.5 * abs(s)) if type2 else lo
    return lo, max(up, lo)


def type_reduced_weights(S, scale, type2=True):
    """Eqs. (22)-(24) with the action-dependent scaling of Eq. (30)."""
    w = np.zeros(3)
    for k in range(3):
        lo, up = memberships(S[k], type2)
        wl = max(0.1, C123[k] * lo)
        wu = max(wl, (C123[k] + 0.5) * up)
        w[k] = 0.5 * (wl + wu) * scale[k]
    return w


def ci_output(S, w):
    """Rule base of Eq. (25). Antecedents are conjunctions (logical AND)."""
    s1, s2 = S[0], S[1]
    d = D_DEAD
    if s1 < -d:
        j = 3 if s2 < -d else (2 if s2 > d else 1)
        return w[0] * (R_I[j] * s1 + R_J[j] * s2 + R_K[j])
    if s1 > d:
        j = 1 if s2 < -d else (2 if s2 > d else 3)
        return w[2] * (-R_I[j] * s1 - R_J[j] * s2 - R_K[j])
    return w[1] * (R_I[0] * s1 + R_J[0] * s2 + R_K[0])


def control_array(S, Sp1, ci):
    """Eq. (26): two-element supplementary control array S_con."""
    a = G_GAIN * S[0] + (2 * Sp1 + 1) * ci + (S[1] + 1) * ci
    b = S[0] + (0.5 * Sp1 + 1) * ci + (0.5 * S[1] + 1) * ci
    return a, b


def action_scale(a):
    """Eq. (30): weight scaling factors (w_a, w_b, w_c) for action a in {0,1,2}."""
    sc = np.ones(3)
    sc[0] = ALPHA_ACT[0]
    if a >= 1:
        sc[1] = ALPHA_ACT[1]
    if a >= 2:
        sc[2] = ALPHA_ACT[2]
    return sc


class Discretiser:
    """Uniform discretisation of the clipped normalised state (10 x 10 x 8)."""
    NB = (10, 10, 8)

    def __call__(self, S):
        idx = 0
        for k, nb in enumerate(self.NB):
            v = min(max(S[k], -2.0), 2.0)
            b = min(int((v + 2.0) / 4.0 * nb), nb - 1)
            idx = idx * nb + b
        return idx

    @property
    def n(self):
        return int(np.prod(self.NB))


class PER:
    """Proportional prioritised experience replay (Schaul et al.)."""

    def __init__(self, cap, alpha, rng):
        self.cap, self.alpha, self.rng = cap, alpha, rng
        self.data = []
        self.prio = np.zeros(cap)
        self.pos = 0

    def add(self, tr, p):
        if len(self.data) < self.cap:
            self.data.append(tr)
        else:
            self.data[self.pos] = tr
        self.prio[self.pos] = p
        self.pos = (self.pos + 1) % self.cap

    def sample(self, bs, beta):
        n = len(self.data)
        pr = self.prio[:n] ** self.alpha
        P = pr / pr.sum()
        idx = self.rng.choice(n, size=min(bs, n), p=P)
        w = (n * P[idx]) ** (-beta)
        w /= w.max()
        return idx, w


class LegacyCIController:
    """ORIGINAL crisp conditional-inference law of the first submission
    (Eqs. 25-26 there). Kept only to document its behaviour in the SI.
    Options:
        type2=False      -> Type-1 TSK (footprint of uncertainty removed)
        learner='double' -> double Q-learning (proposed)
        learner='single' -> standard Q-learning
        learner=None     -> fixed nominal weights (no RL)
        reward in {'norm', 'quad', 'quad_effort'}
    """

    def __init__(self, gains, ng=3, type2=True, learner="double", reward="norm",
                 hp=None, seed=0):
        self.g = gains           # dict: k1,k2,k3 (input scaling), Ke, Km, Kpsi
        self.ng = ng
        self.type2 = type2
        self.learner = learner
        self.reward_kind = reward
        self.hp = dict(alpha=0.05, gamma=0.95, eps0=1.0, eps_min=0.05,
                       eps_decay=0.9995, batch=32, buffer=20000, per_alpha=0.6,
                       per_beta0=0.4, per_beta_inc=1e-4, per_eps=1e-3, lam_u=0.1)
        if hp:
            self.hp.update(hp)
        self.rng = np.random.default_rng(seed)
        self.disc = Discretiser()
        nA = 3
        self.Q1 = np.zeros((self.disc.n, nA))
        self.Q2 = np.zeros((self.disc.n, nA))
        self.buf = PER(self.hp["buffer"], self.hp["per_alpha"], self.rng)
        self.eps = self.hp["eps0"]
        self.beta = self.hp["per_beta0"]
        self.training = True
        self.diff = Differentiator(ng + 1)
        self.trace = None
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.diff.reset()
        self.prev = None
        self.trace = dict(a=[], w=[], ci=[], r=[], td=[], qmean=[], mu=[])

    def _states(self, meas):
        dw = meas["dw"]
        H = meas["H"]
        coi = float(np.dot(H, dw) / H.sum())
        e = np.concatenate([dw, [coi]])
        d1, a1, j1 = self.diff(e)
        g = self.g
        S = np.stack([e / g["k1"], d1 / g["k2"], a1 / g["k3"]], axis=1)   # (ng+1, 3)
        # Euler one-step prediction of the first element (Eqs. 19-21)
        Sp1 = (e + TS * d1) / g["k1"]
        return S, Sp1

    def _reward(self, S, du):
        n = np.linalg.norm(S[:self.ng], axis=1)
        if self.reward_kind == "norm":
            return -float(np.mean(n))
        if self.reward_kind == "quad":
            return -float(np.mean(n ** 2))
        return -float(np.mean(n ** 2)) - self.hp["lam_u"] * float(np.sum((du / 0.1) ** 2))

    def _select(self, s):
        if self.learner is None:
            return 0
        if self.training and self.rng.random() < self.eps:
            return int(self.rng.integers(3))
        q = self.Q1[s] + self.Q2[s] if self.learner == "double" else self.Q1[s]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def _learn(self):
        if len(self.buf.data) < self.hp["batch"]:
            return
        idx, w = self.buf.sample(self.hp["batch"], self.beta)
        self.beta = min(1.0, self.beta + self.hp["per_beta_inc"])
        al, ga = self.hp["alpha"], self.hp["gamma"]
        for j, wi in zip(idx, w):
            s, a, r, s2 = self.buf.data[j]
            if self.learner == "double":
                if self.rng.random() < 0.5:     # update Q1, evaluate with Q2
                    a2 = int(np.argmax(self.Q1[s2]))
                    td = r + ga * self.Q2[s2, a2] - self.Q1[s, a]
                    self.Q1[s, a] += al * wi * td
                else:                            # update Q2, evaluate with Q1
                    a2 = int(np.argmax(self.Q2[s2]))
                    td = r + ga * self.Q1[s2, a2] - self.Q2[s, a]
                    self.Q2[s, a] += al * wi * td
            else:
                td = r + ga * self.Q1[s2].max() - self.Q1[s, a]
                self.Q1[s, a] += al * wi * td
            self.buf.prio[j] = abs(td) + self.hp["per_eps"]

    def _td(self, s, a, r, s2):
        ga = self.hp["gamma"]
        if self.learner == "double":
            t1 = r + ga * self.Q2[s2, int(np.argmax(self.Q1[s2]))] - self.Q1[s, a]
            t2 = r + ga * self.Q1[s2, int(np.argmax(self.Q2[s2]))] - self.Q2[s, a]
            return 0.5 * (abs(t1) + abs(t2))
        return abs(r + ga * self.Q1[s2].max() - self.Q1[s, a])

    # ------------------------------------------------------------------
    def act(self, meas):
        S, Sp1 = self._states(meas)
        ng = self.ng
        # agent state: channel with the largest normalised speed error
        dom = int(np.argmax(np.abs(S[:ng, 0])))
        s_idx = self.disc(S[dom])
        a = self._select(s_idx)
        scale = action_scale(a)
        du = np.zeros(ng + 2)
        cis = []
        for ch in range(ng + 1):
            w = type_reduced_weights(S[ch], scale, self.type2)
            ci = ci_output(S[ch], w)
            cis.append(ci)
            sa, sb = control_array(S[ch], Sp1[ch], ci)
            if ch < ng:
                du[ch] = self.g["Ke"] * sa
            else:
                du[ng] = self.g["Km"] * sa
                du[ng + 1] = self.g["Kpsi"] * sb
        du = clip_du(du, ng)
        r = self._reward(S, du)
        if self.prev is not None and self.learner is not None:
            ps, pa = self.prev
            td = self._td(ps, pa, r, s_idx)
            if self.training:
                self.buf.add((ps, pa, r, s_idx), td + self.hp["per_eps"])
                self._learn()
                self.eps = max(self.hp["eps_min"], self.eps * self.hp["eps_decay"])
            self.trace["td"].append(td)
        self.prev = (s_idx, a)
        tr = self.trace
        tr["a"].append(a); tr["ci"].append(cis[dom]); tr["r"].append(r)
        tr["w"].append(type_reduced_weights(S[dom], scale, self.type2))
        lo, up = memberships(S[dom, 0], self.type2)
        tr["mu"].append((lo, up))
        q = (self.Q1[s_idx] + self.Q2[s_idx]) / 2 if self.learner == "double" else self.Q1[s_idx]
        tr["qmean"].append(float(np.mean(q)))
        return du


# =============================================================================
#  Baselines
# =============================================================================
class PIDController:
    """Decentralised PID stabilisers on each exciter and a PID on the PV
    inverter angle driven by the centre-of-inertia speed deviation."""

    def __init__(self, gains, ng=3):
        self.g, self.ng = gains, ng
        self.diff = Differentiator(ng + 1)
        self.reset()

    def reset(self):
        self.diff.reset()
        self.integ = np.zeros(self.ng + 1)

    def act(self, meas):
        dw, H = meas["dw"], meas["H"]
        e = np.concatenate([dw, [np.dot(H, dw) / H.sum()]])
        d1, _, _ = self.diff(e)
        self.integ += e * TS
        g = self.g
        du = np.zeros(self.ng + 2)
        du[:self.ng] = (g["Kp"] * e[:self.ng] + g["Ki"] * self.integ[:self.ng]
                        + g["Kd"] * d1[:self.ng])
        du[self.ng + 1] = (g["Kp2"] * e[-1] + g["Ki2"] * self.integ[-1] + g["Kd2"] * d1[-1])
        return clip_du(du, self.ng)


class MPCController:
    """Linear MPC on the model linearised at the pre-fault operating point.
    Unconstrained finite-horizon solution (receding horizon, first move
    applied) followed by input saturation; full-state measurement."""

    def __init__(self, plant, horizon=20, q_speed=1e4, r_in=1.0):
        from scipy.linalg import expm
        from .model import deriv
        self.plant, self.ng = plant, plant.ng
        x0, u0 = plant.x0, plant.u0
        n, m = len(x0), len(u0)
        f = lambda x, u: deriv(x, u, plant.Vref, plant.Pm, plant.Zpre, plant.gp,
                               plant.pp, plant.ng, plant.sat_on)
        A = np.zeros((n, n)); B = np.zeros((n, m)); h = 1e-6
        for k in range(n):
            e = np.zeros(n); e[k] = h
            A[:, k] = (f(x0 + e, u0) - f(x0 - e, u0)) / (2 * h)
        for k in range(m):
            e = np.zeros(m); e[k] = h
            B[:, k] = (f(x0, u0 + e) - f(x0, u0 - e)) / (2 * h)
        # exclude the modulation-index input (negligible damping authority)
        cols = list(range(self.ng)) + [self.ng + 1]
        B = B[:, cols]
        M = expm(np.block([[A, B], [np.zeros((len(cols), n + len(cols)))]]) * TS)
        Ad, Bd = M[:n, :n], M[:n, n:]
        Qx = np.zeros(n)
        Qx[1:5 * self.ng:5] = q_speed
        N = horizon
        nu = Bd.shape[1]
        Phi = np.zeros((N * n, n)); Gam = np.zeros((N * n, N * nu))
        Ak = np.eye(n)
        for i in range(N):
            Ak = Ad @ Ak
            Phi[i * n:(i + 1) * n] = Ak
            for j in range(i + 1):
                Gam[i * n:(i + 1) * n, j * nu:(j + 1) * nu] = (
                    np.linalg.matrix_power(Ad, i - j) @ Bd)
        Qb = np.kron(np.eye(N), np.diag(Qx))
        Rb = np.kron(np.eye(N), r_in * np.eye(nu))
        Kfull = -np.linalg.solve(Gam.T @ Qb @ Gam + Rb, Gam.T @ Qb @ Phi)
        self.K = Kfull[:nu]
        self.cols = cols
        self.x = None

    def reset(self):
        pass

    def act(self, meas):
        x = meas["x"]
        v = self.K @ (x - self.plant.x0)
        du = np.zeros(self.ng + 2)
        du[self.cols] = v
        return clip_du(du, self.ng)


# =============================================================================
#  Revised controller: interval type-2 TSK fuzzy stabiliser whose rule-group
#  weights are scheduled by a double-Q agent with prioritised replay.
# =============================================================================
# Consequent coefficients reuse the values of Appendix A: (p, q) pairs
# r_i (speed) and r_j (acceleration); the constant offsets r_k are removed.
P_COEF = np.array([[1.2, 1.3, 1.2],     # rows: s1 set N, Z, P ; cols: s2 set N, Z, P
                   [1.3, 0.5, 1.3],
                   [1.2, 1.3, 1.2]])
Q_COEF = np.array([[0.3, 0.5, 0.3],
                   [0.4, 0.2, 0.4],
                   [0.3, 0.5, 0.3]])
# action set: multiplicative weights (w_N, w_Z, w_P) on the rule groups of s1.
# Selected from the grid {0.5,...,1.5}^2 (w_N = w_P) so that every constant
# action is admissible on the TUNING faults (no sustained oscillation of the
# inverter channel); amplifying both groups by >= 1.25 failed this screen.
ACTIONS = np.array([[1.0, 1.0, 1.0],     # a0 nominal
                    [1.25, 1.0, 1.25],   # a1 amplify large-error groups
                    [0.5, 1.0, 0.5],     # a2 attenuate large-error groups
                    [1.0, 0.5, 1.0],     # a3 attenuate the small-error group
                    [1.0, 1.25, 1.0]])   # a4 amplify the small-error group


def it2_sets(s, type2=True):
    """Lower/upper grades of the three interval type-2 sets N, Z, P on the
    normalised input s. Z uses Eq. (22); N/P are complementary shoulders."""
    a = abs(s)
    zl, zu = max(0.0, 1.0 - a), min(1.0, max(0.0, 1.0 - 0.5 * a))
    if not type2:
        zu = zl
    # shoulders: lower = 1 - upper(Z), upper = 1 - lower(Z), on the matching side
    sl, su = 1.0 - zu, 1.0 - zl
    if s >= 0:
        return (0.0, 0.0), (zl, zu), (sl, su)
    return (sl, su), (zl, zu), (0.0, 0.0)


def it2_tsk(s1, s2, wg, type2=True):
    """Nine-rule IT2 TSK inference with product t-norm and closed-form
    (Nie-Tan) type reduction. wg: weights of the (N, Z, P) groups of s1."""
    A = it2_sets(s1, type2)
    B = it2_sets(s2, type2)
    num = 0.0
    den = 0.0
    for i in range(3):
        for j in range(3):
            fl = A[i][0] * B[j][0]
            fu = A[i][1] * B[j][1]
            phi = fl + fu
            if phi == 0.0:
                continue
            f = P_COEF[i, j] * s1 + Q_COEF[i, j] * s2
            num += phi * wg[i] * f
            den += phi
    return num / den if den > 0 else 0.0, A


class T2TSKFController:
    """Revised proposed controller.
        type2=False        Type-1 TSK (footprint of uncertainty removed)
        learner='double'   double Q-learning (proposed); 'single'; None (fixed a0)
        reward             'norm' (Eq. 33), 'quad', 'quad_effort'
    """
    N_ACT = len(ACTIONS)

    def __init__(self, gains, ng=3, type2=True, learner="double", reward="norm",
                 hp=None, seed=0):
        self.g, self.ng, self.type2 = gains, ng, type2
        self.learner, self.reward_kind = learner, reward
        self.hp = dict(alpha=0.05, gamma=0.95, eps0=1.0, eps_min=0.05,
                       eps_decay=0.9995, batch=32, buffer=20000, per_alpha=0.6,
                       per_beta0=0.4, per_beta_inc=1e-4, per_eps=1e-3, lam_u=0.1,
                       k3=1.0, o1=0.005, o2=0.05, o3=0.5, hold=10)
        if hp:
            self.hp.update(hp)
        self.rng = np.random.default_rng(seed)
        self.disc = Discretiser()
        self.Q1 = np.zeros((self.disc.n, self.N_ACT))
        self.Q2 = np.zeros((self.disc.n, self.N_ACT))
        self.visits = np.zeros((self.disc.n, self.N_ACT), dtype=int)
        self.buf = PER(self.hp["buffer"], self.hp["per_alpha"], self.rng)
        self.eps, self.beta = self.hp["eps0"], self.hp["per_beta0"]
        self.training = True
        self.diff = Differentiator(ng + 1)
        self.reset()

    def reset(self):
        self.diff.reset()
        self.prev = None
        self.k = 0
        self.pending = False
        self.a_cur = 0
        self.r_acc = 0.0
        self.trace = dict(a=[], y=[], r=[], td=[], qmean=[], mu=[], wg=[], qhat=[], R=[])

    def _states(self, meas):
        dw, H = meas["dw"], meas["H"]
        e = np.concatenate([dw, [float(np.dot(H, dw) / H.sum())]])
        d1, a1, _ = self.diff(e)
        g, hp = self.g, self.hp
        S = np.stack([e / g["k1"], d1 / g["k2"], a1 / hp["k3"]], axis=1)      # fuzzy inputs
        O = np.stack([e / hp["o1"], d1 / hp["o2"], a1 / hp["o3"]], axis=1)    # agent observation
        return S, O

    def _reward(self, S, du):
        n = np.linalg.norm(S[:self.ng], axis=1)
        if self.reward_kind == "norm":
            return -float(np.mean(n))
        if self.reward_kind == "quad":
            return -float(np.mean(n ** 2))
        return -float(np.mean(n ** 2)) - self.hp["lam_u"] * float(np.sum((du / 0.1) ** 2))

    def _qsum(self, s):
        return self.Q1[s] + self.Q2[s] if self.learner == "double" else self.Q1[s]

    def _select(self, s):
        if self.learner is None:
            return 0
        if self.training and self.rng.random() < self.eps:
            return int(self.rng.integers(self.N_ACT))
        q = self._qsum(s)
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def _td(self, s, a, r, s2):
        ga = self.hp["gamma"]
        if self.learner == "double":
            t1 = r + ga * self.Q2[s2, int(np.argmax(self.Q1[s2]))] - self.Q1[s, a]
            t2 = r + ga * self.Q1[s2, int(np.argmax(self.Q2[s2]))] - self.Q2[s, a]
            return 0.5 * (abs(t1) + abs(t2))
        return abs(r + ga * self.Q1[s2].max() - self.Q1[s, a])

    def _learn(self):
        if len(self.buf.data) < self.hp["batch"]:
            return
        idx, w = self.buf.sample(self.hp["batch"], self.beta)
        self.beta = min(1.0, self.beta + self.hp["per_beta_inc"])
        al, ga = self.hp["alpha"], self.hp["gamma"]
        for j, wi in zip(idx, w):
            s, a, r, s2 = self.buf.data[j]
            if self.learner == "double":
                if self.rng.random() < 0.5:
                    td = r + ga * self.Q2[s2, int(np.argmax(self.Q1[s2]))] - self.Q1[s, a]
                    self.Q1[s, a] += al * wi * td
                else:
                    td = r + ga * self.Q1[s2, int(np.argmax(self.Q2[s2]))] - self.Q2[s, a]
                    self.Q2[s, a] += al * wi * td
            else:
                td = r + ga * self.Q1[s2].max() - self.Q1[s, a]
                self.Q1[s, a] += al * wi * td
            self.buf.prio[j] = abs(td) + self.hp["per_eps"]

    def act(self, meas):
        S, O = self._states(meas)
        ng = self.ng
        dom = int(np.argmax(np.abs(O[:ng, 0])))
        s_idx = self.disc(O[dom])
        decide = (self.k % self.hp["hold"] == 0)
        self.k += 1
        a = self._select(s_idx) if decide else self.a_cur
        wg = ACTIONS[a]
        du = np.zeros(ng + 2)
        ydom, Adom = 0.0, None
        for ch in range(ng + 1):
            y, A = it2_tsk(S[ch, 0], S[ch, 1], wg, self.type2)
            if ch == dom:
                ydom, Adom = y, A
            if ch < ng:
                du[ch] = self.g["Ke"] * y
            else:
                du[ng] = self.g["Km"] * y
                du[ng + 1] = self.g["Kpsi"] * y
        du = clip_du(du, ng)
        r = self._reward(O, du)
        self.r_acc += r
        if decide:
            if self.prev is not None and self.learner is not None and not meas["faulted"]:
                ps, pa = self.prev
                R = self.r_acc / self.hp["hold"]          # mean reward over the held interval
                td = self._td(ps, pa, R, s_idx)           # next state observed: causal
                if self.training:
                    self.visits[ps, pa] += 1
                    self.buf.add((ps, pa, R, s_idx), td + self.hp["per_eps"])
                    self._learn()
                    self.eps = max(self.hp["eps_min"], self.eps * self.hp["eps_decay"])
                self.trace["td"].append(td)
                if not self.training and self.pending:
                    self.trace["qhat"][-1][1] = R
            self.prev = (s_idx, a)
            self.a_cur = a
            self.r_acc = 0.0
            self.pending = False
            if self.learner is not None and not self.training and not meas["faulted"]:
                self.pending = True
                qa = (self.Q1[s_idx, a] + self.Q2[s_idx, a]) / 2 if self.learner == "double" \
                    else self.Q1[s_idx, a]
                self.trace["qhat"].append([float(qa), None, meas["t"], int(self.visits[s_idx, a])])
        tr = self.trace
        tr["a"].append(a); tr["y"].append(ydom); tr["r"].append(r); tr["wg"].append(wg)
        tr["mu"].append(Adom[1])
        tr["qmean"].append(float(np.mean(self._qsum(s_idx))) if self.learner else 0.0)
        return du
