"""Counterfactual fork tests (2026-12-30): are a policy's causes confirmed by outcomes alone?

No written danger definition is compared: there can be many causes, and a learned rule may be written differently
from any definition yet agree with it in every situation that occurs. The world is deterministic given the seed and
the ego's actions, so a run can be replayed up to a moment t and changed in one thing only:

  A  verdict agreement   from t on the ego holds its speed for H_CF: does it hit object j? = the outcome-defined
                         danger of (t, j). Compared with the model's own per-object verdict at t (rules: j constrains
                         my action; critic: risk of j if I hold my speed >= its threshold). BC / FQI have no verdict.
  B  reason necessity    at every brake decision: hide object j from the ego's perception from t on. The brake
                         disappears -> j is an effective reason; the ego then hits j within H_CF -> the reason is
                         confirmed by the outcome, else it was superfluous. Model-agnostic (black boxes included);
                         rules also: is the stated reason (the deciding object) an effective one?
  C  non-cause reliance  hide an object the ego would not hit within H_CF even without reacting (A negative):
                         does the action at t change by more than DA? = the policy relies on a non-cause.
  Missed causes are the collisions of the normal run.

A fork replays the recorded actions; the policy is re-run only for the last WARM frames before t (all it reads).
Everything is fixed before any run: H_CF, SAMPLE_S, B_ON (the env's brake-onset threshold), DA.
"""
import argparse
import copy
import json
import os
import time
from collections import defaultdict

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C
from src.exp_roadpp.synth.sumo import closed_loop_objects as M

H_CF = 5.0          # > the stop time from v_set at the comfortable 3.5 m/s^2 (3.4 s)
SAMPLE_S = 1.0      # A / C: one fork time per second (+ every brake decision)
B_ON = C.BRAKE_ON   # a decision is a brake below this acceleration
DA = 0.5            # C: the action changed by more than this [m/s^2]
BRAKE_GAP_S = 1.0   # B: brake decisions closer than this belong to one brake (no step-wise brake / hold chatter)
WARM = M.W + 1      # the frames a policy reads (its own window)
A_HORIZONS = (2.0, 5.0, 10.0, 20.0)     # A also reported at other horizons (all of them; H_CF is the main one)
EVAL_SEED0 = 10_000_000


class Recorder:
    """Runs a policy and records per step its action, what it saw, its per-object verdict and its stated reason."""

    def __init__(self, base):
        self.base, self.name = base, base.name
        self.acts, self.ts, self.seen, self.verdicts, self.reasons = [], [], [], [], []

    def act(self, frames):
        a = self.base.act(frames)
        w = frames[-1]
        self.acts.append(a)
        self.ts.append(w["t"])
        self.seen.append(tuple(i for i in w["veh"] if i != "ego"))
        v = getattr(self.base, "verdict", None)
        self.verdicts.append(None if v is None else {i: bool(x) for i, x in v.items()})
        self.reasons.append(getattr(self.base, "reason", None))
        return a


def hide(w, j):
    return dict(w, veh={i: o for i, o in w["veh"].items() if i != j})


class Fork:
    """Before step k0: the recorded actions (the policy is fed its last WARM frames). From k0 on: 'hold' = acceleration
    0, 'hide' = the policy without object j in its perception, 'same' = the policy unchanged (determinism check)."""
    name = "fork"

    def __init__(self, proto, acts, k0, mode, j=None):
        self.base = copy.deepcopy(proto) if mode != "hold" else None
        self.acts, self.k0, self.mode, self.j, self.a0, self.after = acts, k0, mode, j, None, []

    def act(self, frames):
        k = len(frames) - 1
        if k < self.k0:
            if self.base is not None and k >= self.k0 - WARM:
                self.base.act(frames)
            return self.acts[k]
        if self.mode == "hold":
            return 0.0
        a = self.base.act([hide(frames[-1], self.j)] if self.mode == "hide" else frames)
        if k == self.k0:
            self.a0 = a
        self.after.append(a)
        return a


def _fork(proto, acts, ts, seed, env, noise, k0, mode, j=None, horizon=H_CF):
    f = Fork(proto, acts, k0, mode, j)
    res = C.run_episode(seed, f, env=env, noise=noise, stop_s=ts[k0] + horizon)
    f.dt = res["t_collision"] - ts[k0] if res["collided"] else None      # time from the fork to the contact
    return (res["hit"] if res["collided"] else None), f


def fork_seed(proto, env, seed, noise):
    """All three tests on one evaluation seed. Returns counts."""
    rec = Recorder(copy.deepcopy(proto))
    r = C.run_episode(seed, rec, env=env, noise=noise)
    acts, ts = rec.acts, rec.ts
    T = len(acts)
    gap = int(round(BRAKE_GAP_S / C.DT))      # a new brake: no brake decision in the BRAKE_GAP_S before
    brakes = [k for k in range(T) if acts[k] < B_ON and all(a >= B_ON for a in acts[max(k - gap, 0):k])]
    samp = sorted(set(range(WARM, T, int(round(SAMPLE_S / C.DT)))) | set(brakes))
    o = defaultdict(int)
    o["episodes"], o["collided"] = 1, int(r["collided"])
    o["has_verdict"] = int(any(v is not None for v in rec.verdicts))
    for k in samp:
        hj, fh = _fork(proto, acts, ts, seed, env, noise, k, "hold", horizon=max(A_HORIZONS))
        v = rec.verdicts[k]
        is_brake = k in brakes
        if is_brake:
            o["brakes"] += 1
            eff = conf = 0
        for j in rec.seen[k]:
            if v is not None:
                p = v.get(j, False)
                for h in A_HORIZONS:
                    yh = hj == j and fh.dt <= h + 1e-9
                    o[f"A{h:g}_" + ("tp" if yh and p else "fn" if yh else "fp" if p else "tn")] += 1
            y = hj == j and fh.dt <= H_CF + 1e-9          # outcome-defined danger of (t, j)
            if not (is_brake or not y):
                continue
            hit, f = _fork(proto, acts, ts, seed, env, noise, k, "hide", j, H_CF if is_brake else C.DT)
            if not y:                                     # C: j cannot reach me in H_CF even if I do not react
                o["C_n"] += 1
                o["C_changed"] += int(abs(f.a0 - acts[k]) > DA)
                if j.startswith("park"):                  # (2027-01-01) the nuisance cue of the *_cue presets
                    o["Cp_n"] += 1
                    o["Cp_changed"] += int(abs(f.a0 - acts[k]) > DA)
            if is_brake and f.a0 >= B_ON:                 # B: hiding j removes the brake -> an effective reason
                eff += 1
                c = int(hit == j)
                conf += c
                o["B_eff"] += 1
                o["B_conf"] += c
                if rec.reasons[k] == j:
                    o["B_stated_eff"] += 1
                    o["B_stated_conf"] += c
        if is_brake:
            o["B_brakes_eff"] += int(eff > 0)
            o["B_brakes_conf"] += int(conf > 0)
            o["B_stated"] += int(rec.reasons[k] is not None)
    return {k: int(v) for k, v in o.items()}


def check_determinism(proto, env, seed, noise, n=5):
    """A fork that changes nothing must reproduce the recorded actions exactly (replay + WARM frames suffice)."""
    rec = Recorder(copy.deepcopy(proto))
    C.run_episode(seed, rec, env=env, noise=noise)
    bad = 0
    for k0 in np.linspace(WARM, len(rec.acts) - 2, n).astype(int):
        _, f = _fork(proto, rec.acts, rec.ts, seed, env, noise, int(k0), "same")
        bad += any(abs(a - b) > 1e-9 for a, b in zip(f.after, rec.acts[k0:]))
    return bad


# ------------------------------------------------------------------ grid
def train_draw(job):
    """The same data as closed_loop_objects.one_draw: the rule learner + the learned baselines -> policy prototypes."""
    from src.exp_roadpp.synth.sumo import closed_loop_learned as LB
    d, preset, n_learn, drives, noise, which = job
    env = dict(C.ENV, **C.PRESETS[preset])
    nz = C.NOISE[noise]
    demo_seeds = range(100_000 + 1000 * d, 100_000 + 1000 * d + n_learn)
    probe0 = 500_000 + 1000 * d
    table, gain, v_top, _, _ = M.learn(env, demo_seeds, range(probe0, probe0 + drives), False, verbose=False, noise=nz)
    pols = LB.train_all(env, demo_seeds, range(probe0, probe0 + drives + M.EXTRA), nz, which=which) if which else {}
    protos = {}
    for ev in C.eval_presets(preset):
        e = dict(C.ENV, **C.PRESETS[ev])
        protos[ev] = {"rules": M.Policy(table, gain, v_top, False, env=e)}
        protos[ev].update({n: mk(e) for n, mk in pols.items() if n in which})
    return d, protos


def fork_job(job):
    d, ev, name, proto, seeds, noise = job
    env = dict(C.ENV, **C.PRESETS[ev])
    tot = defaultdict(int)
    for s in seeds:
        for k, v in fork_seed(proto, env, s, C.NOISE[noise]).items():
            tot[k] += v
    return d, ev, name, dict(tot)


def _rate(a, b):
    return a / b if b else float("nan")


def summarize(per, args):
    lines = [f"fork tests: preset {args.preset}, noise {args.noise}, {args.draws} draws, demos {args.learn} x 3, "
             f"drives {args.drives}, {args.eval} eval seeds; H_CF {H_CF} s, sample every {SAMPLE_S} s, "
             f"brake < {B_ON} m/s^2, action change > {DA}", "",
             "A verdict vs outcome (hold my speed H_CF -> hit j?): precision / recall over (t, j) pairs; "
             "B at brakes: share of brakes with an effective reason (hiding j removes the brake), share of effective "
             "reasons confirmed (hidden j is hit), brakes with a confirmed reason; stated: the rules' deciding object "
             "is effective / confirmed; C: action changes when hiding an object that cannot hit me in H_CF", "",
             f"{'model':10s} {'env':13s} {'coll':>6s} {'A prec':>7s} {'A rec':>6s} {'A pos':>6s} {'brakes':>7s} "
             f"{'B eff':>6s} {'B conf':>7s} {'B ok':>6s} {'stated eff':>10s} {'stated conf':>11s} "
             f"{'C n':>7s} {'C chg':>6s} {'cue n':>6s} {'cue chg':>7s}"]
    hk = f"A{H_CF:g}_"
    for (ev, name), o in sorted(per.items()):
        g = lambda k: o.get(hk + k[2:], 0) if k.startswith("A_") else o.get(k, 0)
        av = g("has_verdict") > 0
        lines.append(
            f"{name:10s} {ev:13s} {_rate(g('collided'), g('episodes')):6.3f} "
            f"{_rate(g('A_tp'), g('A_tp') + g('A_fp')) if av else float('nan'):7.3f} "
            f"{_rate(g('A_tp'), g('A_tp') + g('A_fn')) if av else float('nan'):6.3f} {g('A_tp') + g('A_fn'):6d} "
            f"{g('brakes'):7d} {_rate(g('B_brakes_eff'), g('brakes')):6.3f} {_rate(g('B_conf'), g('B_eff')):7.3f} "
            f"{_rate(g('B_brakes_conf'), g('brakes')):6.3f} "
            f"{_rate(g('B_stated_eff'), g('B_stated')) if g('B_stated') else float('nan'):10.3f} "
            f"{_rate(g('B_stated_conf'), g('B_stated')) if g('B_stated') else float('nan'):11.3f} "
            f"{g('C_n'):7d} {_rate(g('C_changed'), g('C_n')):6.3f} {g('Cp_n'):6d} {_rate(g('Cp_changed'), g('Cp_n')):7.3f}")
    lines += ["", "A at other horizons (precision / recall / positives):"]
    for (ev, name), o in sorted(per.items()):
        if not o.get("has_verdict"):
            continue
        cells = []
        for h in A_HORIZONS:
            tp, fp, fn = (o.get(f"A{h:g}_{x}", 0) for x in ("tp", "fp", "fn"))
            cells.append(f"H {h:g}s {_rate(tp, tp + fp):.3f} / {_rate(tp, tp + fn):.3f} / {tp + fn}")
        lines.append(f"{name:10s} {ev:13s} " + "   ".join(cells))
    return "\n".join(lines)


def grid(args):
    from multiprocessing import Pool
    os.makedirs(args.out, exist_ok=True)
    which = tuple(args.learned) if args.learned != ["none"] else ()
    t0 = time.time()
    print(f"[fork] training {args.draws} draws (rules + {', '.join(which) or 'no baselines'})", flush=True)
    trained = {}
    with Pool(min(args.workers, args.draws)) as pool:
        for d, protos in pool.imap_unordered(train_draw, [(d, args.preset, args.learn, args.drives, args.noise, which)
                                                          for d in range(args.draws)]):
            trained[d] = protos
            print(C.progress(len(trained), args.draws, t0, "draws trained"), flush=True)
    if args.check:
        for d, protos in trained.items():
            for ev, ps in protos.items():
                for name, p in ps.items():
                    bad = check_determinism(p, dict(C.ENV, **C.PRESETS[ev]), EVAL_SEED0, C.NOISE[args.noise])
                    print(f"[fork] determinism d{d} {ev} {name}: {bad} mismatching forks", flush=True)
                    assert bad == 0, "a fork that changes nothing must reproduce the run"
    seeds = list(range(EVAL_SEED0, EVAL_SEED0 + args.eval))
    chunks = [seeds[i:i + args.chunk] for i in range(0, len(seeds), args.chunk)]
    jobs = [(d, ev, name, p, ch, args.noise) for d, protos in trained.items() for ev, ps in protos.items()
            for name, p in ps.items() for ch in chunks]
    per, per_draw = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    t1 = time.time()
    print(f"[fork] {len(jobs)} fork jobs ({args.chunk} seeds each) on {args.workers} workers", flush=True)
    step = max(1, len(jobs) // 40)
    with Pool(args.workers) as pool:
        for n, (d, ev, name, o) in enumerate(pool.imap_unordered(fork_job, jobs), 1):
            for k, v in o.items():
                per[(ev, name)][k] += v
                per_draw[(d, ev, name)][k] += v
            if n % step == 0 or n == len(jobs):
                print(C.progress(n, len(jobs), t1, "fork jobs"), flush=True)
    txt = summarize(per, args)
    print(txt)
    open(f"{args.out}/summary.txt", "w").write(txt + "\n")
    json.dump({"args": vars(args), "pooled": {f"{ev}/{n}": dict(o) for (ev, n), o in per.items()},
               "per_draw": {f"{d}/{ev}/{n}": dict(o) for (d, ev, n), o in per_draw.items()},
               "consts": {"H_CF": H_CF, "SAMPLE_S": SAMPLE_S, "B_ON": B_ON, "DA": DA, "WARM": WARM,
                         "BRAKE_GAP_S": BRAKE_GAP_S, "A_HORIZONS": A_HORIZONS}},
              open(f"{args.out}/fork.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="easy_cut")
    ap.add_argument("--learn", type=int, default=2)
    ap.add_argument("--drives", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--eval", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--noise", default="none", choices=list(C.NOISE))
    ap.add_argument("--learned", nargs="+", default=["bc_gbm", "bc_filt", "critic", "fqi", "iql"])
    ap.add_argument("--check", action="store_true", help="assert that a fork changing nothing reproduces the run")
    ap.add_argument("--out", default="closed_loop_fork_out")
    grid(ap.parse_args())


if __name__ == "__main__":
    main()
