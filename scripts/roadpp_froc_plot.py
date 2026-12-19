"""(2026-12-19, the user: curves over the false-alarm rate instead of two budgets) Recall vs test false alarms per
minute for R + T + list (rules), GBM and Transformer on ROAD++ (perception only, 2:1:1 split, all folds found).
Per head, fold and system the budget-matched recall (roadpp_det_table.matched: the upper envelope of the system's
val-chosen operating points and (0, 0)) on a fine FA grid; left: mean over heads, line = mean over folds, band =
+- 1 sd over folds, dots = the measured operating points' FA (mean over heads / folds); right: per head (mean over
folds). Runs before 2026-12-19 have 4 operating points (budgets 0.25 .. 1.5): below 0.25 FA/min their curve is a
straight line to (0, 0) - the dense budgets (0.01 .. 1.5) give measured points there.
Usage: python scripts/roadpp_froc_plot.py [--out docs/paper/fig_roadpp_froc.pdf] [--xmax 1.0]"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadpp_det_table as T  # noqa: E402

SYS = [("rules (R+T+list)", "list", "#257de0"), ("GBM", "base", "#f47230"), ("Transformer", "former", "#00b894")]
INK, INK2 = "#191919", "#666666"


def curves(sync, folds, grid, s_fill=("d3hpssofcn", "d3hpssofcnd", "d3hpssofcnq")):
    """{(fold, head, key): recall over grid}, {(fold, head, key): [test FA of the measured points]}"""
    C, P = {}, {}
    s = ("d3hpssofcn", "d3hpssofcnd", "d3hpssofc")
    for f in folds:
        rr = T.collect(sync, f"s211f{f}")
        for h in T.HEADS:
            hg = next((rr[(h, x, "hgb")] for x in s if (h, x, "hgb") in rr and rr[(h, x, "hgb")]["pts"]["base"]), None)
            fo = next((rr[(h, x, "former")] for x in s if (h, x, "former") in rr), None)
            fl = next((rr[(h, x, "hgb")] for x in s_fill if (h, x, "hgb") in rr), None)
            pts = {"list": (fl or {}).get("pts", {}).get("list"), "base": (hg or {}).get("pts", {}).get("base"),
                   "former": (fo or {}).get("pts", {}).get("base")}
            for k, q in pts.items():
                if q:
                    C[(f, h, k)] = np.array([T.matched(q, b) for b in grid])
                    P[(f, h, k)] = [fa for fa, _r in q]
    return C, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--out", default="docs/paper/fig_roadpp_froc.pdf")
    ap.add_argument("--xmax", type=float, default=1.0)
    ap.add_argument("--rules", default="d3hpssofcnl,d3hpssofcnlq,d3hpssofcn,d3hpssofcnd,d3hpssofcnq",
                    help="settings of the rules' curve, first found wins (e.g. d3hpssofcnlq,d3hpssofcnl: log list cut)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folds = [int(x) for x in a.folds.split(",")]
    grid = np.linspace(0.0, a.xmax, 201)[1:]
    C, P = curves(a.sync, folds, grid, tuple(a.rules.split(",")))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(10.5, 4.2))
    gs = fig.add_gridspec(2, 6, width_ratios=[2.2, 2.2, 1, 1, 1, 1], wspace=0.35, hspace=0.45)
    ax = fig.add_subplot(gs[:, :2])
    rows = []
    for name, k, col in SYS:
        per_fold = [np.mean([C[(f, h, k)] for h in T.HEADS], 0) for f in folds
                    if all((f, h, k) in C for h in T.HEADS)]
        if not per_fold:
            continue
        M = np.array(per_fold)
        m, sd = M.mean(0), (M.std(0, ddof=1) if len(M) > 1 else np.zeros(M.shape[1]))
        ax.fill_between(grid, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(grid, m, color=col, lw=2, label=f"{name} ({len(M)} folds)")
        rows.append((name, [float(np.interp(b, grid, m)) for b in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)],
                     [float(np.interp(b, grid, sd)) for b in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)], float(M.mean(1).mean()),
                     float(M.mean(1).std(ddof=1)) if len(M) > 1 else 0.0, M))
    ax.set_xlabel("test false alarms per minute")
    ax.set_ylabel("event recall (mean over 8 heads)")
    ax.set_xlim(0, a.xmax)
    ax.set_ylim(0, 1)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title("ROAD++, perception only, mean over folds (band: $\\pm$1 sd)", fontsize=9, color=INK, loc="left")
    for i, h in enumerate(T.HEADS):
        axh = fig.add_subplot(gs[i // 4, 2 + i % 4])
        for name, k, col in SYS:
            cs = [C[(f, h, k)] for f in folds if (f, h, k) in C]
            if cs:
                axh.plot(grid, np.mean(cs, 0), color=col, lw=1.5)
        axh.set_title(h, fontsize=8, color=INK)
        axh.set_xlim(0, a.xmax)
        axh.set_ylim(0, 1)
        axh.set_xticks([0, a.xmax / 2, a.xmax])
        axh.set_yticks([0, 0.5, 1])
        axh.tick_params(labelsize=7)
        axh.grid(True, color="#eeeeee", lw=0.5)
    npts = {k: np.mean([len(P[x]) for x in P if x[2] == k]) for _n, k, _c in SYS if any(x[2] == k for x in P)}
    fig.text(0.0, -0.04, f"Curves: upper envelope of each run's val-chosen operating points (mean "
             f"{np.mean(list(npts.values())):.0f} per run) and (0, 0), linear in between.", fontsize=7.5, color=INK2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out[:-4] + ".png", dpi=160, bbox_inches="tight")
    print(f"[froc] -> {a.out}")
    print("recall at FA/min 0.02 / 0.05 / 0.1 / 0.25 / 0.5 / 1 (mean over heads and folds, +- sd over folds); area")
    for name, v, sd, ar, asd, M in rows:
        print(f"  {name:18s} " + " / ".join(f"{x:.3f}+-{y:.3f}" for x, y in zip(v, sd)) + f"; area {ar:.3f}+-{asd:.3f}")
    if len(rows) > 1:       # paired per fold (rules - other): crossing points
        for name, v, sd, ar, asd, M in rows[1:]:
            D = rows[0][5] - M
            cross = grid[np.nonzero(np.diff(np.sign(D.mean(0))))[0]]
            print(f"  rules - {name}: area per fold " + " ".join(f"{x:+.3f}" for x in D.mean(1)) +
                  f"; mean curve crosses at FA/min {np.round(cross, 3).tolist()}")
    print("operating points per run (mean):", {k: round(v, 1) for k, v in npts.items()})


if __name__ == "__main__":
    main()
