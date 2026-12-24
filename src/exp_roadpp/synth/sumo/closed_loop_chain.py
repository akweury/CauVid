"""Closed-loop pilot, backward cause chain (2026-12-24, user): the model finds the definition of a collision itself, then
steps back one frame at a time: what always holds just before the current condition turns true.

Step 0 (definition): positives = the collision moments, negatives = every other frame. A literal `f op theta` is a
definition if it is true at every positive (necessary) and at no negative (pure: the same value, the same outcome).
Step i > 0: target = the condition found at step i - 1. Positives = the frame just before each onset of the target
(false there, true in the next frame); negatives = frames where the target is false and stays false in the next frame.
Per feature: the tightest necessary bound (`f >= min over positives` or `f <= max`) and its purity (share of positives
among the frames where it holds); then the best pair of bounds. No time prediction beyond the one frame.

  python -m src.exp_roadpp.synth.sumo.closed_loop_chain [--seeds 300 --steps 3]
"""
import argparse
import itertools

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C
from src.exp_roadpp.synth.sumo import closed_loop_learn as L

NAMES = L.FEATS + ["lead.size"]


def collect(policies, seeds):
    """Per episode: feature matrix [T, F] and the collision flag per frame."""
    eps = []
    for p in policies:
        for s in seeds:
            r = C.run_episode(s, C.POLICIES[p](seed=s), keep_frames=True)
            fx = L.Feats()
            X = np.array([list(fx.step(w)) + [w["veh"]["lead"]["length"]] for w in r["frames"]])
            y = np.zeros(len(X), bool)
            if r["collided"]:
                y[-1] = True
            eps.append((X, y))
    return eps


def holds(X, cond):
    """cond: [(feature index, op, theta)] (a conjunction)."""
    m = np.ones(len(X), bool)
    for i, op, th in cond:
        with np.errstate(invalid="ignore"):
            m &= (X[:, i] >= th) if op == ">=" else (X[:, i] <= th)
    return m


def text(cond):
    return " & ".join(f"{NAMES[i]} {op} {th:.2f}" for i, op, th in cond)


def bounds(P):
    """The tightest necessary bounds per feature over the positives P [n, F]."""
    out = []
    for i in range(P.shape[1]):
        v = P[:, i]
        if np.isfinite(v).all():
            out += [(i, ">=", float(v.min())), (i, "<=", float(v.max()))]
    return out


def purity(cond, Pos, Neg):
    tp, fp = holds(Pos, cond).sum(), holds(Neg, cond).sum()
    return tp / max(tp + fp, 1), int(fp)


def step(eps, target):
    """Positives / negatives of one step. target None: the collision moments themselves (step 0)."""
    pos, neg = [], []
    for X, y in eps:
        if target is None:
            pos.append(X[y]), neg.append(X[~y])
            continue
        t = holds(X, target)
        on = np.flatnonzero(t[1:] & ~t[:-1])            # frame k: false at k, true at k + 1
        stay = np.flatnonzero(~t[1:] & ~t[:-1])
        pos.append(X[on]), neg.append(X[stay])
    return np.concatenate(pos), np.concatenate(neg)


def analyse(Pos, Neg, top=6):
    rows = []
    for b in bounds(Pos):
        pu, fp = purity([b], Pos, Neg)
        rows.append((pu, -fp, [b]))
    rows.sort(key=lambda r: (-r[0], r[1]))
    singles = rows
    # pairs over the best bounds of different features
    cand = [r[2][0] for r in singles[:30]]
    pairs = []
    for a, b in itertools.combinations(cand, 2):
        if a[0] == b[0]:
            continue
        pu, fp = purity([a, b], Pos, Neg)
        pairs.append((pu, -fp, [a, b]))
    pairs.sort(key=lambda r: (-r[0], r[1]))
    return singles[:top], pairs[:top]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--policies", default="no_brake,r3,aeb")
    args = ap.parse_args()
    eps = collect(args.policies.split(","), range(args.seeds))
    target = None
    for k in range(args.steps + 1):
        Pos, Neg = step(eps, target)
        name = "collision moment" if target is None else f"onset of [{text(target)}]"
        print(f"\n== step {k}: positives = {'the' if target is None else 'frame before'} {name}: {len(Pos)}, "
              f"negatives {len(Neg)}")
        singles, pairs = analyse(Pos, Neg)
        print("  necessary bounds (true at every positive), by purity:")
        for pu, nfp, c in singles:
            print(f"    {text(c):40s} purity {pu:.3f}  false hits {-nfp}")
        print("  pairs:")
        for pu, nfp, c in pairs[:4]:
            print(f"    {text(c):60s} purity {pu:.3f}  false hits {-nfp}")
        best = max([singles[0]] + pairs[:1], key=lambda r: (r[0] - 0.02 * (len(r[2]) - 1), r[1]))
        if target is None:      # the definition: midway between the positives' bound and the nearest negative
            i, op, th = best[2][0]
            v = Neg[:, i]
            nb = v[v > th].min() if op == "<=" else v[v < th].max()
            best = (best[0], best[1], [(i, op, round((th + nb) / 2, 3))])
            print(f"  -> definition: {text(best[2])} (purity {best[0]:.3f})")
        else:
            print(f"  -> chosen: {text(best[2])} (purity {best[0]:.3f})")
        target = best[2]


if __name__ == "__main__":
    main()
