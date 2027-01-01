"""Learned baselines for the closed-loop pilot (2026-12-29): the same data as the rule learner
(closed_loop_objects.learn: the demos of DEMOS on the demo seeds + the same number of test drives), no 'lead' label.

Input of every baseline: the standard driving observation (highway-env 'Kinematics' style) - the K nearest other
objects by box distance, each with presence, offsets along / across my heading, box gaps along / across, my speed
minus its speed along my heading, the rate of the lateral gap, its acceleration along my heading; + my speed and
acceleration. All from the same (possibly noisy) frames the rule learner sees, over the same W-frame window.

  bc_gbm / bc_mlp / bc_tree   behaviour cloning: the demonstrators' next acceleration, frames of demos without a
                              collision (the demonstrators include no_brake: its collided episodes are dropped)
  bc_filt                     BC (GBM) on the demos + the test drives, frames not followed by a collision within H
  critic@thr                  per object: P(collision with this object within H | its features, my action) (GBM);
                              act = the highest acceleration of ACC whose max risk over the objects < thr, else the
                              lowest-risk one (the action set includes a full brake the rule learner does not have);
                              thr 0.5 / 0.1 / 0.02 all reported (collisions are rare: 0.5 is too lax)
  iql                         implicit Q-learning (Kostrikov et al. 2022), offline RL on the same MDP as fqi; policy by
                              advantage-weighted regression (in-sample, no unseen action is queried); paper defaults
  fqi                         fitted Q iteration (extra trees) over the K-nearest observation, actions ACC held 0.5 s,
                              reward = min(speed, v_set) / v_set per step, -10 and terminal on a collision; gamma 0.9
The critic's goal is the rule learner's: drive at the top speed of the demos (among the safe actions the one closest
to the cruise controller's acceleration towards it).
Learning curve: fqi / critic with more random drives (--curve 10 100 1000).
"""
import copy
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from src.exp_roadpp.synth.sumo import closed_loop as C
from src.exp_roadpp.synth.sumo import closed_loop_objects as M

warnings.filterwarnings("ignore", category=ConvergenceWarning)      # the MLP's max_iter notice floods the logs

K = 4
ACC = (-8.0, -3.5, 0.0, 1.0)
CRITIC_THR = (0.5, 0.1, 0.02)
VAL_SEEDS = range(9_000_000, 9_000_050)      # critic threshold choice (never the evaluation seeds)
EVAL_SEED0 = 10_000_000                      # the final evaluation block (the 0..n development seeds are not used)
NF_OBJ = 8


def episode_feats(frames, v_set):
    """Per frame: (K-nearest vector, {obj id: per-object vector}). Causal (rates over the past W frames)."""
    ego, objs = M.object_tracks(frames)
    T = len(frames)
    acc_e = M.rate(ego["speed"], np.arange(T))
    per = [dict() for _ in range(T)]
    for i, o in objs.items():
        A = M.object_atoms(ego, o, 1e9)
        sw = A["gyr"]                       # the same fitted lateral slope the rule learner's sw uses
        for j, f in enumerate(o["idx"]):
            per[f][i] = np.array([1.0, A["long"][j], A["long"][j] * 0 + (o["y"][j] - ego["y"][f]), A["gx"][j], A["gy"][j],
                                  A["dv"][j], sw[j], A["a_par"][j]])
    knn = np.zeros((T, 2 + K * NF_OBJ))
    for f in range(T):
        knn[f, 0], knn[f, 1] = ego["speed"][f] / v_set, acc_e[f]
        near = sorted(per[f].values(), key=lambda x: max(x[3], x[4]))[:K]
        for r, x in enumerate(near):
            knn[f, 2 + r * NF_OBJ: 2 + (r + 1) * NF_OBJ] = x
    return knn, per, ego["speed"]


def obj_vec(x, v_ego, v_set):
    return np.concatenate([x[1:], [v_ego / v_set]])


# ------------------------------------------------------------------ policies
class _Base(C.Cruise):
    def __init__(self, env, v_set):
        super().__init__(env)
        self.fr, self.vs = [], v_set

    def _feats(self, frames):
        self.fr.append(frames[-1])
        knn, per, ve = episode_feats(self.fr[-(M.W + 1):], self.vs)
        return knn[-1], per[-1], ve[-1]


class BC(_Base):
    def __init__(self, model, name, env, v_set):
        super().__init__(env, v_set)
        self.model, self.name = model, name

    def act(self, frames):
        x, _, _ = self._feats(frames)
        return float(self.model.predict(x[None])[0])


class Critic(_Base):
    name = "critic"

    def __init__(self, model, env, v_set, thr=0.5, v_top=None, name=None):
        super().__init__(env, v_set)
        self.model, self.thr, self.name = model, thr, name or f"critic@{thr:g}"
        self.v_set = v_top or v_set             # the same goal as the rule learner: the top speed of the demos

    def act(self, frames):
        _, per, ve = self._feats(frames)
        want = self.cruise(ve)                   # the goal: drive at the top demo speed
        self.verdict = {}
        if not per:
            return want
        X = np.array([np.concatenate([obj_vec(x, ve, self.vs), [a]]) for a in ACC for x in per.values()])
        P = self.model.predict_proba(X)[:, 1].reshape(len(ACC), len(per))
        self.verdict = dict(zip(per, P[ACC.index(0.0)] >= self.thr))    # per object: risky if I hold my speed
        p = P.max(axis=1)
        ok = [a for a, r in zip(ACC, p) if r < self.thr]
        if not ok:
            return ACC[int(np.argmin(p))]
        return min(ok, key=lambda a: abs(a - want))


class FQIPolicy(_Base):
    name = "fqi"

    def __init__(self, model, env, v_set):
        super().__init__(env, v_set)
        self.model = model                  # {action: Q regressor}, only the actions with support in the data

    def act(self, frames):
        x, _, _ = self._feats(frames)
        acts = list(self.model)
        q = [float(self.model[a].predict(x[None])[0]) for a in acts]
        return acts[int(np.argmax(q))]


# ------------------------------------------------------------------ data
def collect(env, demo_seeds, drive_seeds, noise):
    demos = [C.run_episode(s, C.POLICIES[p](env=env, seed=s), env=env, keep_frames=True, noise=noise)
             for p in M.DEMOS for s in demo_seeds]
    drives = []
    for s in drive_seeds:
        pol = M.Probe(env=env, seed=s)
        drives.append(C.run_episode(s, pol, env=env, keep_frames=True, noise=noise))
    return demos, drives


def _ego_acc_next(frames):
    a = np.array([w["veh"]["ego"]["acc"] for w in frames])
    return np.append(a[1:], a[-1])


def _mean_acc_ahead(frames, n=M.W):
    a = np.array([w["veh"]["ego"]["acc"] for w in frames])
    return np.array([a[f + 1:f + 1 + n].mean() if f + 1 < len(a) else a[-1] for f in range(len(a))])


def train_bc(demos, drives, v_set, kind="gbm", filtered=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor
    X, y = [], []
    for r in demos + (drives if filtered else []):     # plain BC: every demo; filtered: + own drives; a crashed run drops its last H frames
        knn, _, _ = episode_feats(r["frames"], v_set)
        tgt = _ego_acc_next(r["frames"])
        T = len(r["frames"])
        keep = np.ones(T, bool) if not r["collided"] else np.arange(T) < T - 1 - M.H
        X.append(knn[keep]), y.append(tgt[keep])
    if not sum(len(x) for x in X):      # (2027-01-01, highway-env) every run crashed within H of its start: keep all frames
        X = [episode_feats(r["frames"], v_set)[0] for r in demos + (drives if filtered else [])]
        y = [_ego_acc_next(r["frames"]) for r in demos + (drives if filtered else [])]
    X, y = np.concatenate(X), np.concatenate(y)
    model = {"gbm": lambda: HistGradientBoostingRegressor(max_iter=200, random_state=0),
             "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500, random_state=0)),
             "tree": lambda: DecisionTreeRegressor(max_depth=6, random_state=0)}[kind]()
    return model.fit(X, y)


def train_critic(runs, v_set):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = [], []
    for r in runs:
        _, per, ve = episode_feats(r["frames"], v_set)
        acc = _mean_acc_ahead(r["frames"])
        T = len(r["frames"])
        for f in range(T):
            for i, x in per[f].items():
                X.append(np.concatenate([obj_vec(x, ve[f], v_set), [acc[f]]]))
                y.append(int(r["collided"] and r["hit"] == i and T - 1 - f <= M.H))
    X, y = np.array(X), np.array(y)
    if y.sum() == 0:                                    # no collision seen: a constant 'safe' model
        y[0] = 1
    # no early stopping: its stratified split fails with a single positive (auto-on above 10k samples)
    return HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=0).fit(X, y)


def transitions(runs, v_set):
    """The offline-RL MDP shared by FQI and IQL: K-nearest observation, an action of ACC held W frames (the nearest to
    the mean acceleration over them), reward min(speed, v_set) / v_set, -10 and terminal on a collision."""
    S, A, R, S2, D = [], [], [], [], []
    for r in runs:
        knn, _, ve = episode_feats(r["frames"], v_set)
        acc = _mean_acc_ahead(r["frames"])
        T = len(r["frames"])
        for f in range(0, T - 1, M.W):
            f2 = min(f + M.W, T - 1)
            a = ACC[int(np.argmin([abs(acc[f] - x) for x in ACC]))]
            coll = r["collided"] and f2 == T - 1
            S.append(knn[f]), A.append(a), S2.append(knn[f2]), D.append(coll or f2 == T - 1)
            R.append(-10.0 if coll else min(float(ve[f2]), v_set) / v_set)
    return map(np.array, (S, A, R, S2, D))


def train_fqi(runs, v_set, iters=20, gamma=0.9, min_support=20):
    """One extra-trees regressor per action (standard for a small discrete action set); only actions with >=
    min_support transitions in the data are candidates (no argmax over unseen actions)."""
    from sklearn.ensemble import ExtraTreesRegressor
    S, A, R, S2, D = transitions(runs, v_set)
    acts = [a for a in ACC if (A == a).sum() >= min_support] or [ACC[int(np.argmax([(A == a).sum() for a in ACC]))]]
    q = None
    for _ in range(iters):
        if q is None:
            tgt = R
        else:
            nxt = np.max([q[a].predict(S2) for a in acts], axis=0)
            tgt = R + gamma * np.where(D, 0.0, nxt)
        q = {a: ExtraTreesRegressor(n_estimators=50, min_samples_leaf=5, n_jobs=1, random_state=0)
             .fit(S[A == a], tgt[A == a]) for a in acts}
    return q


class _NumpyMLP:
    """Inference copy of a torch MLP (ReLU hidden layers): picklable, no torch at acting time."""

    def __init__(self, net, mu, sd):
        import torch
        self.W = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                  for m in net if isinstance(m, torch.nn.Linear)]
        self.mu, self.sd = mu, sd

    def __call__(self, x):
        h = (x - self.mu) / self.sd
        for i, (w, b) in enumerate(self.W):
            h = h @ w + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return h


def train_iql(runs, v_set, gamma=0.9, expectile=0.7, beta=3.0, steps=20_000, batch=256, hidden=256, lr=3e-4,
              tau=0.005, seed=0, debug=False):
    """Implicit Q-Learning (Kostrikov et al., ICLR 2022), discrete actions, on the same MDP as FQI (transitions()).
    V: expectile regression of min(Q1, Q2)(s, a_data); Q: r + gamma V(s'); policy: advantage-weighted regression
    exp(beta (Q - V)) (clipped at 100). In-sample only: no Q of an action the data never took is queried. Defaults of
    the paper (expectile 0.7, beta 3, 256x2 MLPs, Adam 3e-4, Polyak 0.005); gamma as FQI's (the same MDP)."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    S, A, R, S2, D = transitions(runs, v_set)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    St, S2t, Rt, Dt = t((S - mu) / sd), t((S2 - mu) / sd), t(R), t(D.astype(float))
    At = torch.as_tensor([ACC.index(a) for a in A], dtype=torch.long)
    nA, nS = len(ACC), S.shape[1]
    mlp = lambda o: torch.nn.Sequential(torch.nn.Linear(nS, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                        torch.nn.ReLU(), torch.nn.Linear(hidden, o))
    q1, q2, v, pi = mlp(nA), mlp(nA), mlp(1), mlp(nA)
    q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    ov, op = torch.optim.Adam(v.parameters(), lr=lr), torch.optim.Adam(pi.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(St)
    for _ in range(steps):
        i = torch.randint(0, n, (min(batch, n),), generator=g)
        s, a, r, s2, d = St[i], At[i], Rt[i], S2t[i], Dt[i]
        with torch.no_grad():
            qt = torch.min(q1t(s), q2t(s)).gather(1, a[:, None])[:, 0]
        u = qt - v(s)[:, 0]                                          # V: expectile of Q over the data's actions
        lv = (torch.abs(expectile - (u < 0).float()) * u ** 2).mean()
        ov.zero_grad(); lv.backward(); ov.step()
        with torch.no_grad():
            y = r + gamma * (1 - d) * v(s2)[:, 0]
        lq = ((q1(s).gather(1, a[:, None])[:, 0] - y) ** 2).mean() + ((q2(s).gather(1, a[:, None])[:, 0] - y) ** 2).mean()
        oq.zero_grad(); lq.backward(); oq.step()
        with torch.no_grad():
            for net, tgt in ((q1, q1t), (q2, q2t)):
                for p_, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - tau).add_(tau * p_)
            w = torch.clamp(torch.exp(beta * (qt - v(s)[:, 0])), max=100.0)
        lp = -(w * torch.log_softmax(pi(s), 1).gather(1, a[:, None])[:, 0]).mean()
        op.zero_grad(); lp.backward(); op.step()
    if debug:                               # diagnostics: also the critics
        return {"pi": _NumpyMLP(pi, mu, sd), "q1": _NumpyMLP(q1, mu, sd), "v": _NumpyMLP(v, mu, sd)}
    return _NumpyMLP(pi, mu, sd)


class IQLPolicy(_Base):
    name = "iql"

    def __init__(self, model, env, v_set):
        super().__init__(env, v_set)
        self.model = model                  # the extracted policy (logits over ACC)

    def act(self, frames):
        x, _, _ = self._feats(frames)
        return ACC[int(np.argmax(self.model(x[None])[0]))]


def train_all(env, demo_seeds, drive_seeds, noise=None, which=("bc_gbm", "bc_mlp", "bc_tree", "bc_filt", "critic", "fqi", "iql")):
    """{name: factory(env) -> policy} trained on the same data as the rule learner."""
    demos, drives = collect(env, demo_seeds, drive_seeds, noise)
    v_set = env["v_set"]
    v_top = max(w["veh"]["ego"]["speed"] for r in demos for w in r["frames"])
    out = {}
    for name in which:
        if name.startswith("bc_") and name != "bc_filt":
            mdl = train_bc(demos, drives, v_set, name[3:])
            out[name] = (lambda mdl, name: lambda e: BC(mdl, name, e, v_set))(mdl, name)
        elif name == "bc_filt":
            mdl = train_bc(demos, drives, v_set, "gbm", filtered=True)
            out[name] = (lambda mdl: lambda e: BC(mdl, "bc_filt", e, v_set))(mdl)
        elif name == "critic":     # risk threshold not tuned on the evaluation: three fixed values (appendix) + the
            mdl = train_critic(demos + drives, v_set)          # one chosen on separate validation seeds (main)
            for thr in CRITIC_THR:
                out[f"critic@{thr:g}"] = (lambda mdl, thr: lambda e: Critic(mdl, e, v_set, thr, v_top))(mdl, thr)
            best = None
            for thr in CRITIC_THR:              # validation: fewest collisions, then the highest speed
                rs = [C.run_episode(s, Critic(mdl, env, v_set, thr, v_top), env=env, noise=noise) for s in VAL_SEEDS]
                sc = (np.mean([r["collided"] for r in rs]), -np.mean([r["mean_speed"] for r in rs]))
                if best is None or sc < best[0]:
                    best = (sc, thr)
            out["critic"] = (lambda mdl, thr: lambda e: Critic(mdl, e, v_set, thr, v_top, name="critic"))(mdl, best[1])
        elif name == "fqi":
            mdl = train_fqi(demos + drives, v_set)
            out[name] = (lambda mdl: lambda e: FQIPolicy(mdl, e, v_set))(mdl)
        elif name == "iql":
            mdl = train_iql(demos + drives, v_set)
            out[name] = (lambda mdl: lambda e: IQLPolicy(mdl, e, v_set))(mdl)
    return out


# ------------------------------------------------------------------ learning curve (more drives for the baselines)
def curve_job(job):
    d, preset, n_learn, n_drives, n_eval, noise, names = job
    env = dict(C.ENV, **C.PRESETS[preset])
    nz = C.NOISE[noise]
    pols = train_all(env, range(100_000 + 1000 * d, 100_000 + 1000 * d + n_learn),
                     range(2_000_000 + 10_000 * d, 2_000_000 + 10_000 * d + n_drives), nz, which=names)
    out = {"draw": d, "drives": n_drives, "eval": {}}
    for ev in C.eval_presets(preset):
        e = dict(C.ENV, **C.PRESETS[ev])
        for name, mk in pols.items():
            rs = [C.run_episode(s, mk(e), env=e, noise=nz) for s in range(EVAL_SEED0, EVAL_SEED0 + n_eval)]
            m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
            out["eval"][f"{ev}/{name}"] = {k: float(m[k]) for k in M.KEYS}
    return out


def main():
    import argparse, json, os, time
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description="learning curve of the learned baselines over the number of drives")
    ap.add_argument("--preset", default="easy_cut")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--learn", type=int, default=2)
    ap.add_argument("--curve", type=int, nargs="+", default=[10, 100, 1000])
    ap.add_argument("--names", nargs="+", default=["critic", "fqi", "iql"])
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--noise", default="none", choices=list(C.NOISE))
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(d, a.preset, a.learn, n, a.eval, a.noise, tuple(a.names)) for n in a.curve for d in range(a.draws)]
    t0, res = time.time(), []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(curve_job, jobs):
            res.append(r)
            print(C.progress(len(res), len(jobs), t0, "curve runs"), flush=True)
    json.dump({"runs": res, "args": vars(a)}, open(f"{a.out}/curve.json", "w"), indent=1)
    lines = [f"learning curve: preset {a.preset}, noise {a.noise}, {a.draws} draws, demos {a.learn} x {len(M.DEMOS)}, eval {a.eval}", ""]
    for key in sorted({k for r in res for k in r["eval"]}):
        for n in a.curve:
            rr = [r["eval"][key] for r in res if r["drives"] == n and key in r["eval"]]
            c = np.array([x["collision"] for x in rr])
            lines.append(f"{key:24s} drives {n:5d}  coll {c.mean():.3f} (worst {c.max():.3f})  near "
                         f"{np.mean([x['near_miss'] for x in rr]):.3f}  unnec/min {np.mean([x['unnecessary_per_min'] for x in rr]):.2f}"
                         f"  v {np.mean([x['mean_speed'] for x in rr]):.2f}  v ok {np.mean([x['mean_speed_ok'] for x in rr]):.2f}"
                         f"  cut/min {np.mean([x['cutins_per_min'] for x in rr]):.2f}  coll/cut "
                         f"{np.mean([x['coll_per_cutin'] for x in rr]):.3f}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{a.out}/curve.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
