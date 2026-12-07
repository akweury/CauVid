"""Why do the rules alarm too late for junction brakes when a lead vehicle is there? (2026-12-07; the user: with a
minimum lead of 0.5 s, R + timing stays at 0.87 recall on the lead scene, the GBM reaches 1.0, while on the ego-alone
scene both are at ~0.99. Hypothesis: the lead shifts the ego's braking at the junction - earlier, at another distance
to the stop line - so the junction cues learned for the timing fire too late.)

Groups of test brake onsets (causes of `brake_causes`: approach / in the junction / red light):
  A  lead scene, detected by R + timing (an alarm >= min lead before the onset)
  B  lead scene, missed by R + timing
  C  ego-alone scene (every junction onset; the reference timing without a lead)
Per group the SUMO truth (tier C, diagnosis only) over the 4 s before the onset: the ego's speed and acceleration,
time / distance to the stop line, required deceleration to stop, in the junction, time since the stop line; the lead's
gap, time headway, speed, closing speed. Also when R / R + timing / the GBM first alarm before the onset.

    ./run_roadpp_docker.sh --gpu none --late_diag -- --exp sumo_lead_l0 --machine dgx-jing \
        --ld_prim <lead prim_rules.json> --ld_ref_exp sumo_ego_l0 --ld_ref_prim <ego prim_rules.json>
Writes <output_dir>/sync/<time>_late_diag/late_diag.md / .json / trajectories.png.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import gzip
import json
from pathlib import Path

import numpy as np

JUNCTION = ("approach, turning", "approach, straight", "in junction, turning", "in junction, straight",
            "red / amber light", "after junction")
QS = ["speed", "ego_acc", "t_junction", "to_junction", "a_req_stop", "in_junction", "t_since_stopline",
      "lead_gap", "t_lead", "lead_speed", "lead_closing"]
HIST, STEP = 40, 1                      # 4 s before the onset, every frame
LAGS = list(range(0, HIST + 1, STEP))
SHOW = (0, 5, 10, 20, 30, 40)           # frames before the onset in the tables
FPS = 10


def dataset_of(machine, exp):
    from src.exp_roadpp import config
    cfg = Path(__file__).resolve().parent / "exp_config" / f"{exp}.json"
    name = json.loads(cfg.read_text()).get("dataset_name", exp) if cfg.exists() else exp
    return Path(config.synthetic_dataset_path(machine, name))


def video_q(dataset, vid):
    """(T, QS) SUMO truth of the ego (nan without a world file)."""
    from src.exp_roadpp import concept_loop as cl
    w = Path(dataset) / "meta" / "world" / f"{vid}.json.gz"
    if not w.exists():
        return None
    with gzip.open(w, "rt") as fh:
        Q = cl.world_quantities(json.load(fh), cl.map_spec(dataset, vid), cl.ego_route(dataset, vid))
    col = {n: Q[:, cl.QUANT.index(n)].astype(float) for n in cl.QUANT}
    sp = col["speed"]
    acc = np.r_[np.nan, np.diff(sp) * FPS]
    out = np.stack([acc if n == "ego_acc" else col[n] for n in QS], 1)
    return out


def _job(a):
    dataset, vid, onsets = a
    Q = video_q(dataset, vid)
    if Q is None:
        return vid, None
    T = len(Q)
    res = {}
    for o in onsets:
        S = np.full((len(QS), len(LAGS)), np.nan)
        for j, lag in enumerate(LAGS):
            t = o - lag
            if 0 <= t < T:
                S[:, j] = Q[t]
        res[o] = S
    return vid, res


def first_before(frames, o, lo=0):
    """Frames before the onset of the earliest alarm of the last alarm run that reaches into [o - 60, o)."""
    fs = sorted(f for f in frames if lo <= f < o)
    if not fs:
        return None
    start = fs[-1]
    for f in reversed(fs[:-1]):
        if f == start - 1:
            start = f
        else:
            break
    return o - start


def cases(prim):
    d = json.loads(Path(prim).read_text())
    out = []
    for c in d.get("onset_cases") or []:
        if c["cause"] not in JUNCTION:
            continue
        o, lo = int(c["onset"]), int(c.get("lo", 0))
        g = c.get("gbm") or []
        thr = c.get("gbm_thr")
        gf = [lo + i for i, s in enumerate(g) if thr is not None and s >= thr]
        out.append({"vid": c["vid"], "onset": o, "cause": c["cause"], "det_T": bool(c.get("det_T")),
                    "det_R": bool(c.get("det_R")), "det_gbm": bool(c.get("det_gbm")), "late_R": bool(c.get("late_R")),
                    "lead_R": first_before(c.get("alarm_R") or [], o), "lead_T": first_before(c.get("alarm_T") or [], o),
                    "lead_gbm": first_before(gf, o)})
    return out, d


def main():
    from concurrent.futures import ProcessPoolExecutor
    from src.exp_roadpp import config, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--ld_prim", type=str, required=True, help="prim_rules.json of the lead scene (min lead run)")
    parser.add_argument("--ld_ref_exp", type=str, default="sumo_ego_l0")
    parser.add_argument("--ld_ref_prim", type=str, default="", help="prim_rules.json of the reference scene")
    parser.add_argument("--ld_workers", type=int, default=12)
    args = parser.parse_args()
    args = config.machine_setup(args)
    ds_lead = dataset_of(args.machine, args.exp)
    ds_ref = dataset_of(args.machine, args.ld_ref_exp)
    lead_cases, dl = cases(args.ld_prim)
    ref_cases, _dr = cases(args.ld_ref_prim) if args.ld_ref_prim else ([], None)
    groups = {"A lead scene, R+T detected": [c for c in lead_cases if c["det_T"]],
              "B lead scene, R+T missed": [c for c in lead_cases if not c["det_T"]],
              "C ego alone (all)": ref_cases}
    jobs = {}
    for g, cs in groups.items():
        ds = ds_ref if g.startswith("C") else ds_lead
        for c in cs:
            jobs.setdefault((str(ds), c["vid"]), []).append(c["onset"])
    traj = {}
    todo = [(ds, v, o) for (ds, v), o in jobs.items()]
    if args.ld_workers > 0:
        with ProcessPoolExecutor(args.ld_workers) as ex:
            got = list(ex.map(_job, todo, chunksize=4))
    else:
        got = [_job(a) for a in todo]
    for (ds, vid, _o), (_v, res) in zip(todo, got):
        for o, S in (res or {}).items():
            traj[(ds, vid, o)] = S
    out = config.sync_dir(args, "late_diag")
    md = ["# Junction brakes: detected vs missed by R + timing (lead scene) vs the ego-alone scene", "",
          f"Lead scene: {args.exp} ({Path(args.ld_prim).name} in {Path(args.ld_prim).parent.name}); reference: "
          f"{args.ld_ref_exp}. SUMO truth (diagnosis only); lags in s before the onset; t_lead = gap / ego speed.", ""]
    rep = {}
    for g, cs in groups.items():
        ds = str(ds_ref if g.startswith("C") else ds_lead)
        S = np.stack([traj[(ds, c["vid"], c["onset"])] for c in cs if (ds, c["vid"], c["onset"]) in traj]) \
            if cs else np.zeros((0, len(QS), len(LAGS)))
        rep[g] = {"n": len(cs), "with_truth": int(len(S)), "S": S, "cases": cs}
    # 1. per quantity the median per group at the shown lags
    md += ["## Truth before the onset: median (per group)", ""]
    hdr = "| quantity | group | n | " + " | ".join(f"-{l / FPS:g} s" for l in SHOW) + " |"
    md += [hdr, "|---|---|---|" + "---|" * len(SHOW)]
    import warnings
    for qi, q in enumerate(QS):
        for g, r in rep.items():
            S = r["S"]
            if not len(S):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = [np.nanmedian(S[:, qi, LAGS.index(l)]) for l in SHOW]
            md.append(f"| {q} | {g} | {len(S)} | " + " | ".join("-" if not np.isfinite(v) else f"{v:.2f}" for v in med)
                      + " |")
    # 2. alarm timing
    md += ["", "## When do the systems first alarm before the onset (frames; the run's alarms, R / R+T / GBM)", "",
           "| group | n | R: alarm >= 5 frames before | R+T: >= 5 | GBM: >= 5 | R: median first alarm | R+T | GBM |",
           "|---|---|---|---|---|---|---|---|"]
    for g, r in rep.items():
        cs = r["cases"]
        if not cs:
            continue
        frac = lambda k: np.mean([(c[k] or 0) >= 5 for c in cs])
        med = lambda k: np.median([c[k] for c in cs if c[k] is not None]) if any(c[k] is not None for c in cs) else np.nan
        md.append(f"| {g} | {len(cs)} | {frac('lead_R'):.2f} | {frac('lead_T'):.2f} | {frac('lead_gbm'):.2f} | "
                  f"{med('lead_R'):.0f} | {med('lead_T'):.0f} | {med('lead_gbm'):.0f} |")
    # 3. the missed onsets one by one
    md += ["", "## The missed onsets (group B)", "",
           "| video | onset | cause | first alarm before (R / R+T / GBM, frames) | at -0.5 s: speed / t_junction / "
           "a_req_stop / lead gap / t_lead | at -2 s: same |", "|---|---|---|---|---|---|"]
    gB = "B lead scene, R+T missed"
    for c in rep[gB]["cases"]:
        S = traj.get((str(ds_lead), c["vid"], c["onset"]))
        f = lambda l: "-" if S is None else " / ".join(
            "-" if not np.isfinite(S[QS.index(q), LAGS.index(l)]) else f"{S[QS.index(q), LAGS.index(l)]:.1f}"
            for q in ("speed", "t_junction", "a_req_stop", "lead_gap", "t_lead"))
        md.append(f"| {c['vid']} | {c['onset']} | {c['cause']} | {c['lead_R']} / {c['lead_T']} / {c['lead_gbm']} | "
                  f"{f(5)} | {f(20)} |")
    # 4. causes per group
    md += ["", "## Causes per group", "", "| group | " + " | ".join(JUNCTION) + " |", "|---|" + "---|" * len(JUNCTION)]
    for g, r in rep.items():
        from collections import Counter
        cz = Counter(c["cause"] for c in r["cases"])
        md.append(f"| {g} | " + " | ".join(str(cz.get(k, 0)) for k in JUNCTION) + " |")
    # plots: median and IQR per group over the lags
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(3, 4, figsize=(16, 10))
        tx = -np.array(LAGS) / FPS
        cols = {"A": "#2b6cb0", "B": "#c53030", "C": "#718096"}
        for qi, q in enumerate(QS):
            ax = axs.flat[qi]
            for g, r in rep.items():
                S = r["S"]
                if not len(S):
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = np.nanmedian(S[:, qi], 0)
                    lo_, hi_ = np.nanpercentile(S[:, qi], 25, 0), np.nanpercentile(S[:, qi], 75, 0)
                ax.plot(tx, m, color=cols[g[0]], label=f"{g} ({len(S)})")
                ax.fill_between(tx, lo_, hi_, color=cols[g[0]], alpha=0.15)
            ax.axvline(-0.5, color="k", lw=0.8, ls=":")
            ax.set_title(q)
            ax.set_xlabel("s before the onset")
        axs.flat[len(QS) - 1].legend(fontsize=8)
        for ax in list(axs.flat)[len(QS):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "trajectories.png", dpi=110)
        md += ["", "![trajectories](trajectories.png)"]
    except Exception as e:      # plots are optional
        md += ["", f"(no plot: {e})"]
    (out / "late_diag.md").write_text("\n".join(md) + "\n")
    warnings.simplefilter("ignore", RuntimeWarning)
    js = {g: {"n": r["n"], "cases": r["cases"],
              "median": {q: [None if not np.isfinite(v) else float(v) for v in
                             (np.nanmedian(r["S"][:, qi], 0) if len(r["S"]) else [])] for qi, q in enumerate(QS)}}
          for g, r in rep.items()}
    (out / "late_diag.json").write_text(json.dumps({"lags": LAGS, "quantities": QS, "groups": js}, indent=1))
    print("[late] " + ", ".join(f"{g}: {r['n']}" for g, r in rep.items()))
    print(f"[late] {out / 'late_diag.md'}")


if __name__ == "__main__":
    main()
