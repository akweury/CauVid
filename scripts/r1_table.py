#!/usr/bin/env python3
"""(2026-12-15) R1 (P0): the result table and statistics of the real-data shortcut benchmark (scripts/rpp_shortcut.sh).

Reads <root>/<exp>/sync/*/prim_rules.json (+ prim_rules.md) of the R1 runs (one per distractor D, fold k, rho and run
type) and writes r1_table.md / r1_table.json / r1_table.tex to --out (the md also to stdout). Plain python + numpy (no
prim_rules import): runs locally on the synced results and on the server.

Run identity: json "tag" = sc_<d>_f<k>_<rho>_<run> (rpp_shortcut.sh --pr_tag); else json "args" (the split file ->
fold / rho, the run flags -> run type); else, with --legacy, the old runs: the real fold id from the test clip names
(shortcut_clips.py: crc32("fold:<video>") % K), rho / clean from the train row counts of the md (per D and fold: the
largest count >= 1.5x the smallest = clean, then the smaller = rho 100, the larger = rho 90; a guess when one is
missing), the run type from the json (as the earlier sc_tab.py). Duplicate identities: the newest run dir wins.

Systems per run (per clip [tp, fp, det, onsets, at-risk frames] = prim_rules.event_counts):
  R          the rules R alone at their fixed alarms (video_events[clip]["R"])
  RT@B       R / R + timing corrector at the val-chosen threshold of budget B (timing.budgets[*].timed; per clip
             "timed_videos"; old runs: per clip only when the row's system is R alone = video_events R, else the pooled
             row numbers only, no CI)
  BL@B       the baseline (GBM, or the Transformer for --pr_baseline_model former) at its val-chosen threshold of
             budget B ("gbm_val" / "gbm_val_videos")
  BLT@B      the baseline at the TEST-chosen threshold (gbm_test, else the top-level budgets' gbm): an oracle upper
             bound, pooled numbers only
Pooled over folds per (D, rho, run): recall = sum det / sum onsets, FA/min = sum fp / (sum risk / fps / 60) (not a fold
mean), FA split into negative clips (no onset; in the reversed tests the clips WITH D) and positive clips (their
history, no D). 95% CIs: percentile bootstrap over source videos (resampled within each fold; fixed seed). Paired
comparisons on identical test clips: the same bootstrap draws for both runs + an exact two-sided McNemar test on the
per-onset detections (each positive clip holds one onset).

  python3 scripts/r1_table.py --since 20261215-1640 [--legacy] [--tex docs/paper/tab_r1.tex]
"""
import argparse
import json
import math
import re
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FPS_DEFAULT = 10
D_INFO = {"lpark": ("veh", "LftParking"), "rpav": ("ped", "RhtPav"), "rpark": ("veh", "rightParking")}
RHO_RUNS = ("noint", "ours", "forced", "rban1", "rban2", "gban", "fplain", "fban")
NAT_RUNS = ("clean", "cleanours", "fclean")
RUN_ORDER = RHO_RUNS + NAT_RUNS
RHO_ORDER = ("100", "90", "nat")
TAG_RE = re.compile(r"^sc_([a-z0-9]+)_f(\d+)_([a-z0-9]+)_([a-z]+\d*)$")
ROWS_RE = re.compile(r"Rows: train (\d+), val (\d+), test (\d+); onsets with rows train (\d+), val (\d+), test (\d+)")
# rules comparisons on per-clip R (and RT at --budget); baseline comparisons at every budget
PAIRS_RULES = (("ours", "noint"), ("forced", "noint"), ("rban1", "ours"), ("rban2", "ours"), ("rban1", "noint"),
               ("rban2", "noint"), ("cleanours", "clean"))
PAIRS_BL = (("gban", "noint"), ("fban", "fplain"))
RECOVERY_RUNS = ("ours", "forced", "rban1", "rban2")


def bkey(B):
    return f"{float(B):g}"


def video_of(clip):
    return re.sub(r"_c\d+$", "", re.sub(r"__ped[01]$", "", clip))


def nan_if(x):
    return float("nan") if x is None else float(x)


def rates(t, fps):
    tp, fp, det, on, risk = (float(x) for x in t)
    return {"recall": det / on if on else float("nan"), "fa": fp / (risk / fps / 60) if risk else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "tp": tp, "fp": fp, "det": det, "onsets": on, "risk": risk}


def f2(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def fci(v, ci, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if not ci or any(c is None or math.isnan(c) for c in ci):
        return f2(v, nd)
    return f"{v:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def jsafe(o):
    if isinstance(o, dict):
        return {str(k): jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsafe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.ndarray):
        return jsafe(o.tolist())
    return o


# ------------------------------------------------------------------------------------------------ loading
def parse_split(name):
    """split file name -> (fold, rho) or None: split_rho100_f1.json -> (1, '100'), split_nat_f2_rev.json -> (2, 'nat');
    natural tests: split_rho100_f1_nat.json -> (1, '100nat'), split_nat_f2.json -> (2, 'natnat')."""
    n = Path(str(name)).name
    m = re.match(r"split_rho(\d+)_f(\d+)(_nat)?\.json$", n)
    if m:
        return int(m.group(2)), m.group(1) + ("nat" if m.group(3) else "")
    m = re.match(r"split_nat_f(\d+)(_rev)?\.json$", n)
    if m:
        return int(m.group(1)), "nat" if m.group(2) else "natnat"
    return None


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def run_type_from_args(a, nat):
    """The run type of rpp_shortcut.sh from prim_rules' args (contract 6)."""
    if str(a.get("pr_baseline_model", "hgb")) == "former":
        return "fban" if str(a.get("pr_gbm_int", "none")) == "ban" else ("fclean" if nat else "fplain")
    try:
        rb = int(a.get("pr_int_random_ban", -1))
    except (TypeError, ValueError):
        rb = -1
    if rb >= 0:
        return f"rban{rb}"
    if str(a.get("pr_gbm_int", "none")) == "ban":
        return "gban"
    if a.get("pr_int"):
        if truthy(a.get("pr_int_on_request", "False")):
            return "cleanours" if nat else "ours"
        return "forced"
    return "clean" if nat else "noint"


def run_type_legacy(j):
    """As the earlier sc_tab.py: (type, requested)."""
    ir = j.get("int_request")
    it = bool(j.get("interventional"))
    var = (j.get("gbm_int") or {}).get("variant")
    if j.get("baseline_model") == "former":
        return "fban" if var == "ban" else "fplain"
    if ir is not None:
        return "ours"
    if it and var == "ban":
        return "gban"
    if it:
        return "forced"
    return "noint"


def rows_from_rates(row, on_tot, risk_tot, fps):
    """[tp, fp, det, onsets, risk] of a pooled row {event_precision, event_recall, fa_per_min} (or the top-level
    budgets' {det, recall, precision, fa}) over the run's test set."""
    rec = row.get("event_recall", row.get("recall"))
    fa = row.get("fa_per_min", row.get("fa"))
    prec = row.get("event_precision", row.get("precision"))
    if rec is None or fa is None:
        return None
    det = int(row["det"]) if row.get("det") is not None else int(round(float(rec) * on_tot))
    fp = int(round(float(fa) * risk_tot / fps / 60))
    p = float(prec or 0.0)
    tp = det if p >= 1.0 else int(round(p * fp / (1.0 - p))) if p > 0 else 0
    return np.array([tp, fp, det, on_tot, risk_tot], float)


def load_run(d_dir, exp, a):
    try:
        j = json.loads((d_dir / "prim_rules.json").read_text())
    except (OSError, ValueError) as e:
        return None, f"unreadable json ({e})"
    md_p = d_dir / "prim_rules.md"
    md = md_p.read_text() if md_p.exists() else ""
    m = ROWS_RE.search(md)
    r = {"dir": str(d_dir), "name": d_dir.name, "ts": d_dir.name[:15], "exp": exp, "legacy": False,
         "fps": float(j.get("fps") or FPS_DEFAULT), "baseline": "Transformer" if j.get("baseline_model") == "former"
         else "GBM", "ap_rules": j.get("ap_rules"), "ap_gbm": j.get("ap_gbm"),
         "train_rows": int(m.group(1)) if m else None, "train_onsets": int(m.group(4)) if m else None,
         "test_onsets_md": int(m.group(6)) if m else None, "notes": []}
    dname = exp[len("rpp_sc_"):] if exp.startswith("rpp_sc_") else exp
    tag = j.get("tag") or ""
    tm_ = TAG_RE.match(tag) if tag else None
    args_ = j.get("args") if isinstance(j.get("args"), dict) else None
    ve = j.get("video_events") or {}
    if tm_:
        r.update(d=tm_.group(1), fold=int(tm_.group(2)), rho=tm_.group(3), run=tm_.group(4), id_src="tag")
    elif args_ is not None:
        ex_ = str(args_.get("exp") or exp)
        sp = parse_split(args_.get("pr_split_file") or "")
        if sp is None:
            return None, f"args without a parsable --pr_split_file ({args_.get('pr_split_file')!r})"
        r.update(d=ex_[len("rpp_sc_"):] if ex_.startswith("rpp_sc_") else dname, fold=sp[0], rho=sp[1],
                 run=run_type_from_args(args_, sp[1] in ("nat", "natnat")), id_src="args")
    elif a.legacy:
        folds_ = sorted({zlib.crc32(f"fold:{video_of(c)}".encode()) % a.folds for c in ve})
        if len(folds_) != 1:
            return None, f"legacy: test clips of {len(folds_)} folds {folds_}"
        if r["train_rows"] is None:
            return None, "legacy: no 'Rows:' line in prim_rules.md"
        r.update(d=dname, fold=folds_[0], rho=None, run=run_type_legacy(j), id_src="legacy", legacy=True)
    else:
        return None, "no tag / args (old run: use --legacy)"
    ir = j.get("int_request")
    r["requested"] = None if ir is None else bool(ir.get("run"))
    # per-clip systems
    fps = r["fps"]
    Rc = {c: np.array(v["R"], float) for c, v in ve.items() if v.get("R") is not None}
    r["clips"] = sorted(Rc)
    on_tot = float(sum(v[3] for v in Rc.values()))
    risk_tot = float(sum(v[4] for v in Rc.values()))
    if not Rc:
        r["notes"].append("no video_events")
    tim = j.get("timing") or {}
    texts_R = (j.get("invented_texts") or {}).get("R") or ((tim.get("rules") or {}).get("R_rules")) or []
    r["R_rules"] = list(texts_R)
    r_empty = bool(tim.get("r_empty")) or not texts_R
    r["r_empty"] = r_empty
    if tim.get("reason"):
        r["notes"].append(f"timing: {tim['reason']}")
    sysd = {"R": {"clips": Rc, "label": "R", "exact": True}} if Rc else {}
    rows = tim.get("budgets") or []
    top = j.get("budgets") or {}
    for B in a.budget_list:
        row = next((x for x in rows if abs(float(x.get("budget", -1)) - B) < 1e-9), None) or {}
        k = bkey(B)
        t_ = row.get("timed")
        if t_:
            lab = t_.get("system") or "R+T"
            if isinstance(row.get("timed_videos"), dict):
                sysd[f"RT@{k}"] = {"clips": {c: np.array(v, float) for c, v in row["timed_videos"].items()},
                                   "label": lab, "exact": True, "theta": t_.get("theta")}
            elif lab == "R" and Rc:         # R alone chosen on val: its test alarms are video_events R
                sysd[f"RT@{k}"] = {"clips": Rc, "label": "R", "exact": True, "theta": None, "via": "R"}
            else:
                tot = rows_from_rates(t_, on_tot, risk_tot, fps)
                if tot is not None:
                    sysd[f"RT@{k}"] = {"tot": tot, "label": lab, "exact": False, "theta": t_.get("theta")}
        elif r_empty and Rc:                # no rules: no alarms (all zero), the budget is met trivially
            sysd[f"RT@{k}"] = {"clips": Rc, "label": "R (empty)", "exact": True, "theta": None, "via": "R"}
        g_ = row.get("gbm_val")
        if g_:
            if isinstance(row.get("gbm_val_videos"), dict):
                sysd[f"BL@{k}"] = {"clips": {c: np.array(v, float) for c, v in row["gbm_val_videos"].items()},
                                   "label": r["baseline"], "exact": True, "theta": g_.get("theta")}
            else:
                tot = rows_from_rates(g_, on_tot, risk_tot, fps)
                if tot is not None:
                    sysd[f"BL@{k}"] = {"tot": tot, "label": r["baseline"], "exact": False, "theta": g_.get("theta")}
        gt_ = row.get("gbm_test")
        src = "gbm_test"
        if not gt_:                         # old runs without the timing rows: the top-level budgets (test threshold)
            tb = next((v for kk, v in top.items() if abs(float(kk) - B) < 1e-9), None) or {}
            gt_, src = tb.get("gbm"), "budgets.gbm"
        if gt_:
            tot = rows_from_rates(gt_, on_tot, risk_tot, fps)
            if tot is not None:
                sysd[f"BLT@{k}"] = {"tot": tot, "label": r["baseline"] + " (test thr)", "exact": False, "src": src}
    r["sys"] = sysd
    r["audit"] = audit_of(j, r)
    return r, None


def legacy_rho(runs, notes):
    """Old runs: rho / clean per (exp, fold) from the train row counts."""
    by = defaultdict(list)
    for r in runs:
        if r["legacy"]:
            by[(r["exp"], r["fold"])].append(r)
    for (exp, f), rs in sorted(by.items()):
        counts = sorted({r["train_rows"] for r in rs})
        lo = counts[0]
        clean = {c for c in counts if c >= 1.5 * lo}
        rest = [c for c in counts if c not in clean]
        lab = {c: "nat" for c in clean}
        for i, c in enumerate(rest):
            lab[c] = ("100", "90")[i] if i < 2 else f"?{c}"
        if len(rest) == 1:
            notes.append(f"legacy {exp} f{f}: one non-clean train size ({rest[0]} rows) -> taken as rho 100 (a guess)")
        for r in rs:
            r["rho"] = lab[r["train_rows"]]
            if r["rho"] == "nat":
                r["run"] = {"noint": "clean", "ours": "cleanours"}.get(r["run"], r["run"])


# ------------------------------------------------------------------------------------------------ audit / ban
def family_of(stem):
    return re.split(r"[:{]", stem, maxsplit=1)[0]


def class_of(fam):
    return fam.split(".", 1)[0]


def audit_of(j, r):
    it = j.get("interventional") or {}
    fam = it.get("family") or {}
    out = {"interventional": bool(it), "mode": fam.get("mode"), "no_cause": fam.get("no_cause"),
           "informative_pairs": fam.get("informative_pairs"), "changed_pairs": fam.get("changed_pairs"),
           "banned_atoms": fam.get("banned_atoms"), "flagged_atoms": fam.get("flagged_atoms"),
           "flagged_not_agent": fam.get("flagged_not_agent") or [], "random_ban": fam.get("random_ban"),
           "rules_with_banned": fam.get("rules_with_banned")}
    bps = fam.get("banned_per_stem")
    if isinstance(bps, dict):
        out["banned_per_stem"] = {k: int(v) for k, v in bps.items() if v}
        out["banned_stems"] = sorted(out["banned_per_stem"])
    else:                                   # old runs: the flagged stems, banned with their stem scope on no_cause
        out["banned_per_stem"] = None
        out["banned_stems"] = sorted(fam.get("stems") or []) if (fam.get("no_cause") or fam.get("mode") ==
                                                                 "cause_family") else []
    kept = [k.get("rule", "") if isinstance(k, dict) else str(k) for k in (j.get("kept") or [])]
    out["kept"] = len(kept)
    out["kept_texts"] = kept
    return out


def short_stems(stems, bps=None):
    """Unbound stems one by one (with their banned atoms when known), bound ones ('{...}': one stem per bound
    conjunction) as a count per family; the full lists are in the json."""
    one = [f"`{s}`" + (f" ({bps[s]})" if bps and s in bps else "") for s in stems if "{" not in s]
    bound = defaultdict(int)
    for s in stems:
        if "{" in s:
            bound[family_of(s)] += 1
    return ", ".join(one + [f"{n} bound `{f}:{{..}}`" for f, n in sorted(bound.items())])


def audit_flags(a_, d, suspect):
    """Per run: banned stems by family, the stems without D's label, flags (LEAK? = a family of another class than D,
    or tl / ego; cause? = a stem without D's label that names a plausible cause, --suspect)."""
    cls, lab = D_INFO.get(d, (None, None))
    rb = a_.get("random_ban") or None
    cert = sorted(rb.get("true_stems") or []) if rb else a_["banned_stems"]       # what the certificate bans
    by_fam = defaultdict(list)
    for s in a_["banned_stems"]:
        by_fam[family_of(s)].append(s)
    flags, notd, leak, cause = [], [], [], []
    for s in cert:
        fm = family_of(s)
        c_ = class_of(fm)
        if lab and lab in s:
            continue
        notd.append(s)
        if (cls and c_ != cls) or c_ in ("tl", "ego") or fm.startswith(("tl", "ego")):
            leak.append(s)
        elif suspect and re.search(suspect, s):
            cause.append(s)
    if leak:
        flags.append("LEAK? " + short_stems(leak))
    if cause:
        flags.append("cause? " + short_stems(cause))
    if rb and lab and any(lab in s for s in (rb.get("stems") or [])):
        flags.append(f"random ban holds {lab}")
    kd = [t for t in a_["kept_texts"] if lab and lab in t]
    return {"by_family": {k: len(v) for k, v in sorted(by_fam.items())}, "certified": cert, "not_d": notd,
            "leak": leak, "cause": cause, "flags": flags, "kept_with_d": len(kd)}


# ------------------------------------------------------------------------------------------------ statistics
def boot_sums(fold_mats, n_boot, seed):
    """fold_mats: per fold a (videos, systems, 5) array -> (n_boot, systems, 5) sums; videos resampled with
    replacement within each fold (the folds are fixed by design)."""
    rng = np.random.default_rng(seed)
    S = None
    for M in fold_mats:
        V = M.shape[0]
        if V == 0:
            continue
        W = rng.multinomial(V, np.full(V, 1.0 / V), size=n_boot).astype(float)
        s = np.einsum("bv,vsk->bsk", W, M)
        S = s if S is None else S + s
    return S


def boot_rates(S, fps):
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = S[..., 2] / S[..., 3]
        fa = S[..., 1] / (S[..., 4] / fps / 60)
    return rec, fa


def pct(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def mcnemar(b, c):
    """Exact two-sided McNemar: binomial(b + c, 1/2) on the discordant pairs."""
    n = int(b + c)
    if n == 0:
        return 1.0
    k = int(min(b, c))
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def fold_matrix(clip_dicts, clips):
    """(videos, systems, 5) sums per source video of the given clips."""
    vids = sorted({video_of(c) for c in clips})
    ix = {v: i for i, v in enumerate(vids)}
    M = np.zeros((len(vids), len(clip_dicts), 5))
    for s, cd in enumerate(clip_dicts):
        for c in clips:
            if c in cd:
                M[ix[video_of(c)], s] += cd[c]
    return M


def pool(runs, key, fps, n_boot, seed):
    """Pooled metrics of one system over the runs (one per fold)."""
    have = [(r, r["sys"][key]) for r in runs if key in r["sys"]]
    if not have:
        return None
    tot = np.zeros(5)
    exact = all(s_["exact"] for _r, s_ in have)
    neg, pos = np.zeros(5), np.zeros(5)
    for _r, s_ in have:
        if s_["exact"]:
            for v in s_["clips"].values():
                tot += v
                (pos if v[3] > 0 else neg)[:] += v
        else:
            tot += s_["tot"]
    out = {"folds": sorted(r["fold"] for r, _s in have), "exact": exact, "tot": tot.tolist(),
           "labels": sorted({s_["label"] for _r, s_ in have}),
           "label_per_fold": {r["fold"]: s_["label"] for r, s_ in have}}
    out.update({k: v for k, v in rates(tot, fps).items()})
    out["ci_recall"] = out["ci_fa"] = None
    out["fa_neg"] = rates(neg, fps)["fa"] if exact else None
    out["fa_pos"] = rates(pos, fps)["fa"] if exact else None
    out["clips"] = sum(len(s_["clips"]) for _r, s_ in have) if exact else None
    if exact and n_boot:
        S = boot_sums([fold_matrix([s_["clips"]], list(s_["clips"])) for _r, s_ in have], n_boot, seed)
        if S is not None:
            rec, fa = boot_rates(S[:, 0], fps)
            out["ci_recall"], out["ci_fa"] = pct(rec), pct(fa)
    return out


def paired(ra, rb, key, fps, n_boot, seed):
    """A - B on identical test clips of the same folds (ra / rb: {fold: run})."""
    folds = sorted(f for f in set(ra) & set(rb) if key in ra[f]["sys"] and key in rb[f]["sys"])
    if not folds:
        return None
    A = [ra[f]["sys"][key] for f in folds]
    Bs = [rb[f]["sys"][key] for f in folds]
    out = {"folds": folds, "exact": all(x["exact"] for x in A + Bs)}
    if not out["exact"]:                    # pooled numbers only: the difference, no CI / test
        ta = sum((x["tot"] if not x["exact"] else np.sum(list(x["clips"].values()), 0)) for x in A)
        tb = sum((x["tot"] if not x["exact"] else np.sum(list(x["clips"].values()), 0)) for x in Bs)
        pa, pb = rates(ta, fps), rates(tb, fps)
        out.update(recall_a=pa["recall"], recall_b=pb["recall"], fa_a=pa["fa"], fa_b=pb["fa"],
                   d_recall=pa["recall"] - pb["recall"], d_fa=pa["fa"] - pb["fa"], det_a=pa["det"], det_b=pb["det"],
                   onsets=pa["onsets"], ci_d_recall=None, ci_d_fa=None, a_only=None, b_only=None, p_mcnemar=None)
        return out
    mats, ta, tb, b, c, n_clip, n_diff = [], np.zeros(5), np.zeros(5), 0, 0, 0, 0
    for x, y in zip(A, Bs):
        ca, cb = set(x["clips"]), set(y["clips"])
        n_diff += len(ca ^ cb)
        clips = sorted(ca & cb)
        n_clip += len(clips)
        for cl in clips:
            va, vb = x["clips"][cl], y["clips"][cl]
            ta += va
            tb += vb
            if va[3] > 0 or vb[3] > 0:
                b += max(0.0, min(va[2], va[3]) - min(vb[2], vb[3]))
                c += max(0.0, min(vb[2], vb[3]) - min(va[2], va[3]))
        mats.append(fold_matrix([x["clips"], y["clips"]], clips))
    pa, pb = rates(ta, fps), rates(tb, fps)
    out.update(clips=n_clip, clips_not_shared=n_diff, recall_a=pa["recall"], recall_b=pb["recall"], fa_a=pa["fa"],
               fa_b=pb["fa"], d_recall=pa["recall"] - pb["recall"], d_fa=pa["fa"] - pb["fa"], det_a=pa["det"],
               det_b=pb["det"], onsets=pa["onsets"], a_only=int(b), b_only=int(c), p_mcnemar=mcnemar(b, c),
               ci_d_recall=None, ci_d_fa=None)
    if n_boot:
        S = boot_sums(mats, n_boot, seed)
        if S is not None:
            ra_, fa_ = boot_rates(S[:, 0], fps)
            rb_, fb_ = boot_rates(S[:, 1], fps)
            out["ci_d_recall"], out["ci_d_fa"] = pct(ra_ - rb_), pct(fa_ - fb_)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    loc = REPO / "src" / "exp_roadpp" / "output" / "roadpp"
    ap.add_argument("--root", default=str(loc if loc.exists() else Path("/storage-01/ml-jsha/CauVid_output/roadpp")))
    ap.add_argument("--exps", default="rpp_sc_lpark,rpp_sc_rpav,rpp_sc_rpark")
    ap.add_argument("--since", default="", help="YYYYMMDD-HHMMSS: skip older run dirs (names start with the time)")
    ap.add_argument("--budgets", default="0.25,0.5,1,1.5")
    ap.add_argument("--budget", type=float, default=1.0, help="the budget of the paper table (FA/min)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws (0: no CIs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3, help="K of shortcut_clips.py --folds (legacy fold ids, grid)")
    ap.add_argument("--out", default="", help="default <root>/rpp_shortcut/sync/<time>_r1_table/")
    ap.add_argument("--tex", default="", help="also write the LaTeX table here (e.g. docs/paper/tab_r1.tex)")
    ap.add_argument("--tex_shortcut", default="", help="also write the shortcut table (e.g. docs/paper/tab_r1_shortcut.tex)")
    ap.add_argument("--tex_ci", action="store_true", help="CIs in the LaTeX cells (default: only in the md)")
    ap.add_argument("--tex_rules", default="RT", choices=["RT", "R"],
                    help="rules rows of the LaTeX table: R / R + T at --budget (val threshold) or R alone")
    ap.add_argument("--legacy", action="store_true", help="also read old runs without tag / args (see the doc)")
    ap.add_argument("--suspect", default=r"Stop|Brake|Red|Amber|Jun|Xing|Wait2X|lead|in_lane|VehLane|ttc|tau|hw",
                    help="regex: a banned stem without D's label that names a plausible cause is flagged 'cause?'")
    a = ap.parse_args()
    a.budget_list = [float(x) for x in a.budgets.split(",") if x.strip()]
    if all(abs(a.budget - B) > 1e-9 for B in a.budget_list):
        a.budget_list.append(a.budget)
    root = Path(a.root)
    exps = [e.strip() for e in a.exps.split(",") if e.strip()]
    notes, skipped, runs = [], [], []
    for exp in exps:
        sd = root / exp / "sync"
        if not sd.is_dir():
            notes.append(f"{exp}: no {sd}")
            continue
        for d_dir in sorted(p for p in sd.iterdir() if p.is_dir()):
            if a.since and d_dir.name < a.since:
                continue
            if not (d_dir / "prim_rules.json").exists():
                continue
            r, why = load_run(d_dir, exp, a)
            if r is None:
                skipped.append(f"{exp}/{d_dir.name}: {why}")
            else:
                runs.append(r)
    legacy_rho(runs, notes)
    fps_all = sorted({r["fps"] for r in runs})
    fps = fps_all[0] if fps_all else float(FPS_DEFAULT)
    if len(fps_all) > 1:
        notes.append(f"runs with different fps {fps_all}: pooled with {fps}")
    # duplicates: the newest dir wins
    by_id = defaultdict(list)
    for r in runs:
        by_id[(r["d"], r["fold"], r["rho"], r["run"])].append(r)
    dups, R = [], {}
    for k, rs in by_id.items():
        rs.sort(key=lambda r: r["name"])
        R[k] = rs[-1]
        if len(rs) > 1:
            dups.append({"id": "sc_{}_f{}_{}_{}".format(*k), "used": rs[-1]["name"],
                         "dropped": [r["name"] for r in rs[:-1]]})
    ds = [e[len("rpp_sc_"):] if e.startswith("rpp_sc_") else e for e in exps]
    ds += sorted({k[0] for k in R} - set(ds))
    rhos = list(RHO_ORDER) + sorted({k[2] for k in R} - set(RHO_ORDER))
    runs_known = list(RUN_ORDER) + sorted({k[3] for k in R} - set(RUN_ORDER))

    def group(d, rho, run):
        return {k[1]: r for k, r in R.items() if k[0] == d and k[2] == rho and k[3] == run}

    keys = ["R"] + [f"{p}@{bkey(B)}" for B in a.budget_list for p in ("RT", "BL", "BLT")]
    pooled = []
    for d in ds:
        for rho in rhos:
            for run in runs_known:
                g = group(d, rho, run)
                if not g:
                    continue
                rs = [g[f] for f in sorted(g)]
                ent = {"d": d, "rho": rho, "run": run, "folds": sorted(g), "legacy": any(r["legacy"] for r in rs),
                       "baseline": rs[0]["baseline"],
                       "ap_rules": float(np.mean([r["ap_rules"] for r in rs if r["ap_rules"] is not None]))
                       if any(r["ap_rules"] is not None for r in rs) else None,
                       "ap_baseline": float(np.mean([r["ap_gbm"] for r in rs if r["ap_gbm"] is not None]))
                       if any(r["ap_gbm"] is not None for r in rs) else None, "sys": {}}
                for key in keys:
                    p_ = pool(rs, key, fps, 0 if key.startswith("BLT") else a.boot, a.seed)
                    if p_ is not None:
                        ent["sys"][key] = p_
                pooled.append(ent)
    P = {(e["d"], e["rho"], e["run"]): e for e in pooled}

    # paired comparisons
    pairs_out = []
    kb = bkey(a.budget)
    for d in ds:
        for rho in rhos:
            for A_, B_ in PAIRS_RULES:
                if (A_ in NAT_RUNS) != (rho == "nat"):
                    continue
                ga, gb = group(d, rho, A_), group(d, rho, B_)
                if not ga or not gb:
                    continue
                for key in ("R", f"RT@{kb}"):
                    p_ = paired(ga, gb, key, fps, a.boot, a.seed)
                    if p_ is not None:
                        pairs_out.append({"d": d, "rho": rho, "run_a": A_, "run_b": B_, "sys": key, "kind": "rules", **p_})
            for A_, B_ in PAIRS_BL:
                ga, gb = group(d, rho, A_), group(d, rho, B_)
                if not ga or not gb:
                    continue
                for B in a.budget_list:
                    p_ = paired(ga, gb, f"BL@{bkey(B)}", fps, a.boot, a.seed)
                    if p_ is not None:
                        pairs_out.append({"d": d, "rho": rho, "run_a": A_, "run_b": B_, "sys": f"BL@{bkey(B)}",
                                          "kind": ga[min(ga)]["baseline"], **p_})

    # recovery = (x - noint) / (clean - noint) on the folds with all three
    recov = []

    def rec_row(d, rho, x, key_x, key_ref, kind):
        gx, gn, gc = group(d, rho, x), group(d, rho, "noint"), group(d, "nat", "clean")
        folds = sorted(f for f in set(gx) & set(gn) & set(gc) if key_x in gx[f]["sys"] and key_ref in gn[f]["sys"]
                       and key_ref in gc[f]["sys"])
        if not folds:
            return None
        px = pool([gx[f] for f in folds], key_x, fps, 0, 0)
        pn = pool([gn[f] for f in folds], key_ref, fps, 0, 0)
        pc = pool([gc[f] for f in folds], key_ref, fps, 0, 0)
        row = {"d": d, "rho": rho, "x": x, "sys": key_x, "kind": kind, "folds": folds,
               "exact": px["exact"] and pn["exact"] and pc["exact"]}
        for m in ("recall", "fa"):
            row[f"{m}_noint"], row[f"{m}_x"], row[f"{m}_clean"] = pn[m], px[m], pc[m]
            den = pc[m] - pn[m]
            row[f"rec_{m}"] = (px[m] - pn[m]) / den if abs(den) > 1e-12 else float("nan")
        return row

    for d in ds:
        for rho in ("100", "90"):
            for x in RECOVERY_RUNS:
                for key in ("R", f"RT@{kb}"):
                    rw = rec_row(d, rho, x, key, key, "rules")
                    if rw:
                        recov.append(rw)
            rw = rec_row(d, rho, "gban", f"BL@{kb}", f"BL@{kb}", "GBM")
            if rw:
                recov.append(rw)

    # completeness grid
    comp = {"expected": 0, "present": 0, "missing": [], "extra": []}
    for d in ds:
        for f in range(a.folds):
            for run in RUN_ORDER:
                for rho in (("nat",) if run in NAT_RUNS else ("100", "90")):
                    comp["expected"] += 1
                    if (d, f, rho, run) in R:
                        comp["present"] += 1
                    else:
                        comp["missing"].append(f"sc_{d}_f{f}_{rho}_{run}")
    for k in sorted(R, key=str):
        if k[3] not in RUN_ORDER or (k[3] in NAT_RUNS) != (k[2] == "nat") or k[2] not in RHO_ORDER:
            comp["extra"].append("sc_{}_f{}_{}_{}".format(*k))

    # audit
    aud = []
    for k in sorted(R, key=lambda k: (ds.index(k[0]) if k[0] in ds else 99, rhos.index(k[2]), k[1],
                                      runs_known.index(k[3]))):
        r = R[k]
        a_ = r["audit"]
        fl = audit_flags(a_, k[0], a.suspect)
        lab = D_INFO.get(k[0], (None, None))[1]
        aud.append({"d": k[0], "fold": k[1], "rho": k[2], "run": k[3], "dir": r["name"], "requested": r["requested"],
                    **{x: a_[x] for x in ("interventional", "mode", "no_cause", "informative_pairs", "changed_pairs",
                                          "banned_atoms", "flagged_atoms", "flagged_not_agent", "banned_per_stem",
                                          "banned_stems", "random_ban", "kept")},
                    **fl, "R_rules": r["R_rules"], "R_rules_with_d": [t for t in r["R_rules"] if lab and lab in t]})

    out_dir = Path(a.out) if a.out else root / "rpp_shortcut" / "sync" / f"{time.strftime('%Y%m%d-%H%M%S')}_r1_table"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_md(a, root, exps, runs, R, dups, skipped, notes, comp, pooled, P, pairs_out, recov, aud, ds, rhos,
                   runs_known, fps)
    tex = render_tex(a, P, ds)
    (out_dir / "r1_table.md").write_text(md)
    (out_dir / "r1_table.tex").write_text(tex)
    if a.tex_shortcut:
        Path(a.tex_shortcut).write_text(render_tex_shortcut(a, P, ds))
    if a.tex:
        Path(a.tex).write_text(tex)
    rep = {"meta": {"root": str(root), "exps": exps, "since": a.since, "budgets": a.budget_list, "budget": a.budget,
                    "boot": a.boot, "seed": a.seed, "fps": fps, "folds": a.folds, "legacy": a.legacy,
                    "tex_rules": a.tex_rules, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
           "notes": notes, "skipped": skipped, "duplicates": dups, "completeness": comp,
           "runs": [{**{k_: r[k_] for k_ in ("d", "fold", "rho", "run", "name", "exp", "legacy", "id_src",
                                             "baseline", "requested", "ap_rules", "ap_gbm", "train_rows",
                                             "train_onsets", "r_empty", "notes")},
                     "clips": len(r["clips"]),
                     "sys": {kk: {"label": s_["label"], "exact": s_["exact"], "theta": s_.get("theta"),
                                  "tot": (np.sum(list(s_["clips"].values()), 0) if s_["exact"] and s_["clips"]
                                          else s_.get("tot", np.zeros(5)))} for kk, s_ in r["sys"].items()}}
                    for r in sorted(R.values(), key=lambda r: (r["d"], r["rho"], r["fold"], r["run"]))],
           "pooled": pooled, "paired": pairs_out, "recovery": recov, "audit": aud}
    (out_dir / "r1_table.json").write_text(json.dumps(jsafe(rep), indent=1))
    print(md)
    print(f"[r1_table] -> {out_dir}" + (f" (+ {a.tex})" if a.tex else ""), file=sys.stderr)


# ------------------------------------------------------------------------------------------------ rendering
def sys_cell(p_, m):
    if p_ is None:
        return "--"
    s = fci(p_[m], p_.get(f"ci_{m}"))
    return s + ("" if p_["exact"] or s == "--" else "*")


def render_md(a, root, exps, runs, R, dups, skipped, notes, comp, pooled, P, pairs_out, recov, aud, ds, rhos,
              runs_known, fps):
    L = [f"# R1 table ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Root `{root}`, exps {', '.join(exps)}, since {a.since or '-'}; {len(runs)} runs read, {len(R)} identities "
         f"({sum(r['legacy'] for r in R.values())} legacy: fold from the clip names, rho from the train sizes). "
         f"Pooled over folds: recall = sum det / sum onsets, FA/min = sum false episodes / (sum at-risk frames / "
         f"{fps:g} / 60). 95% CIs: bootstrap over source videos within each fold ({a.boot} draws, seed {a.seed}). "
         f"`*` = pooled numbers only (an old run without per-clip rows: no CI). Budget systems: R+T = R / R + timing "
         f"corrector at the val threshold of the budget; the baseline at its val threshold; 'test thr' = the "
         f"baseline at the TEST-chosen threshold (an oracle upper bound). FA neg = on the clips without an onset (in "
         f"the reversed tests: the clips WITH D); FA pos = on the positive clips' history (no D).", ""]
    for n in notes:
        L.append(f"- note: {n}")
    if dups:
        L += ["", "Duplicate identities (the newest dir used):", ""]
        L += [f"- {d_['id']}: {d_['used']} (dropped {', '.join(d_['dropped'])})" for d_ in dups]
    if skipped:
        L += ["", f"Skipped run dirs ({len(skipped)}):", ""] + [f"- {s}" for s in skipped]
    # 1. completeness
    L += ["", "## 1. Completeness", "",
          f"{comp['present']} of {comp['expected']} expected runs present (rho 100 / 90: {', '.join(RHO_RUNS)}; "
          f"nat: {', '.join(NAT_RUNS)}).", ""]
    cols = [(f, rho) for f in range(a.folds) for rho in RHO_ORDER]
    for d in ds:
        L += [f"**{d}**", "", "| run | " + " | ".join(f"f{f} {rho}" for f, rho in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for run in RUN_ORDER:
            cells = []
            for f, rho in cols:
                exp_ = (rho == "nat") == (run in NAT_RUNS)
                r = R.get((d, f, rho, run))
                cells.append(("ok" + (" (L)" if r["legacy"] else "")) if r else ("**miss**" if exp_ else ""))
            L.append(f"| {run} | " + " | ".join(cells) + " |")
        L.append("")
    if comp["extra"]:
        L += ["Runs outside the grid: " + ", ".join(comp["extra"]), ""]
    # 2. pooled main table
    L += ["## 2. Pooled over folds", ""]
    for d in ds:
        for rho in rhos:
            ents = [P[(d, rho, run)] for run in runs_known if (d, rho, run) in P]
            if not ents:
                continue
            L += [f"### {d}, rho {rho}", "", "Rules R alone (fixed alarms, per clip):", "",
                  "| run | folds | clips | onsets | det | recall [95% CI] | FA/min [95% CI] | FA neg (D) | FA pos | "
                  "precision | AP rules / baseline (fold mean) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for e in ents:
                p_ = e["sys"].get("R")
                if p_ is None:
                    L.append(f"| {e['run']} | {','.join(map(str, e['folds']))} | -- |" + " -- |" * 8)
                    continue
                L.append(f"| {e['run']} | {','.join(map(str, p_['folds']))} | {p_['clips']} | {p_['onsets']:.0f} | "
                         f"{p_['det']:.0f} | {sys_cell(p_, 'recall')} | {sys_cell(p_, 'fa')} | {f2(p_['fa_neg'])} | "
                         f"{f2(p_['fa_pos'])} | {f2(p_['precision'])} | {f2(e['ap_rules'], 3)} / "
                         f"{f2(e['ap_baseline'], 3)} |")
            L += ["", "At fixed FA/min budgets (val thresholds):", "",
                  "| run | budget | rules sys (folds) | recall [CI] | FA/min [CI] | baseline | recall [CI] | "
                  "FA/min [CI] | FA neg (D) | FA pos | test thr: recall / FA |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for e in ents:
                for B in a.budget_list:
                    k = bkey(B)
                    rt, bl, bt = (e["sys"].get(f"{p}@{k}") for p in ("RT", "BL", "BLT"))
                    sysn = ", ".join(f"{lab} f{f}" for f, lab in sorted(rt["label_per_fold"].items())) if rt else "--"
                    L.append(f"| {e['run']} | {k} | {sysn} | {sys_cell(rt, 'recall')} | {sys_cell(rt, 'fa')} | "
                             f"{e['baseline']}" + (f" (f{','.join(map(str, bl['folds']))})" if bl else "") +
                             f" | {sys_cell(bl, 'recall')} | {sys_cell(bl, 'fa')} | "
                             f"{f2(bl['fa_neg']) if bl else '--'} | {f2(bl['fa_pos']) if bl else '--'} | "
                             f"{(f2(bt['recall']) + ' / ' + f2(bt['fa'])) if bt else '--'} |")
            L.append("")
    # 3. paired
    L += ["## 3. Paired comparisons (identical test clips)", "",
          "A - B on the folds both ran; CIs: paired video bootstrap (the same draws for A and B); McNemar: exact "
          "two-sided on the per-onset detections (b = A only, c = B only).", "",
          "| D | rho | A - B | system | folds | clips | onsets | det A / B | recall A / B | d recall [CI] | "
          "FA A / B | d FA [CI] | b / c | McNemar p |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p_ in pairs_out:
        star = "" if p_["exact"] else "*"
        bc = "--" if p_["a_only"] is None else f"{p_['a_only']} / {p_['b_only']}"
        pm = "--" if p_["p_mcnemar"] is None else f"{p_['p_mcnemar']:.3g}"
        shared = f" ({p_['clips_not_shared']} not shared)" if p_.get("clips_not_shared") else ""
        L.append(f"| {p_['d']} | {p_['rho']} | {p_['run_a']} - {p_['run_b']} | {p_['sys']} ({p_['kind']}) | "
                 f"{','.join(map(str, p_['folds']))} | {p_.get('clips', '--')}{shared} | {p_['onsets']:.0f} | "
                 f"{p_['det_a']:.0f} / {p_['det_b']:.0f} | {f2(p_['recall_a'])} / {f2(p_['recall_b'])} | "
                 f"{fci(p_['d_recall'], p_['ci_d_recall'])}{star} | {f2(p_['fa_a'])} / {f2(p_['fa_b'])} | "
                 f"{fci(p_['d_fa'], p_['ci_d_fa'])}{star} | {bc} | {pm} |")
    # 4. recovery
    L += ["", "## 4. Recovery = (x - noint) / (clean - noint)", "",
          "On the folds where x, noint (same rho) and clean ran (the same reversed test clips). 1 = as clean, "
          "0 = as no intervention.", "",
          "| D | rho | x | system | folds | recall noint / x / clean | recovery recall | FA noint / x / clean | "
          "recovery FA |", "|---|---|---|---|---|---|---|---|---|"]
    for r_ in recov:
        L.append(f"| {r_['d']} | {r_['rho']} | {r_['x']} | {r_['sys']} ({r_['kind']}){'' if r_['exact'] else '*'} | "
                 f"{','.join(map(str, r_['folds']))} | {f2(r_['recall_noint'])} / {f2(r_['recall_x'])} / "
                 f"{f2(r_['recall_clean'])} | {f2(r_['rec_recall'])} | {f2(r_['fa_noint'])} / {f2(r_['fa_x'])} / "
                 f"{f2(r_['fa_clean'])} | {f2(r_['rec_fa'])} |")
    # 5. audit / ban
    L += ["", "## 5. Audit and ban", "",
          "requested: the audit asked for the intervention (ours / cleanours; - = not asked). Banned stems grouped by "
          "family (the prefix before ':' / '{'). not-D stems: certified stems without D's label (rban: the true "
          "certificate's stems). LEAK? = a family of another class than D, or tl / ego; cause? = a not-D stem that "
          f"names a plausible cause (--suspect `{a.suspect}`). kept: rules kept after the ban (with D's label).", "",
          "| D | f | rho | run | requested | no cause | inf. pairs (changed) | banned atoms | banned stems by family | "
          "not-D stems | flags | random ban | kept (with D) | R rules with D |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in aud:
        bps = x["banned_per_stem"]
        nd = short_stems(x["not_d"], bps) or "-"
        rb = x["random_ban"]
        rbs = (f"seed {rb.get('seed')}: {len(rb.get('stems') or [])} stems, {rb.get('banned_atoms')} atoms (true "
               f"{len(rb.get('true_stems') or [])} stems, {rb.get('true_banned_atoms')} atoms)") if rb else "-"
        if rb and rb.get("banned_live_atoms") is not None:      # (2026-12-15) sizes matched on live atoms
            rbs += (f"; live {rb['banned_live_atoms']} vs {rb.get('true_live_atoms')}"
                    + (" (TOO FEW candidates)" if rb.get("short") else ""))
        req = "-" if x["requested"] is None else ("yes" if x["requested"] else "no")
        L.append(f"| {x['d']} | {x['fold']} | {x['rho']} | {x['run']} | {req} | {x['no_cause'] if x['interventional'] else '-'} | "
                 f"{x['informative_pairs'] if x['interventional'] else '-'} ({x['changed_pairs'] if x['interventional'] else '-'}) | "
                 f"{x['banned_atoms'] if x['interventional'] else '-'} | "
                 f"{', '.join(f'{k} {v}' for k, v in x['by_family'].items()) or '-'} | {nd} | "
                 f"{'; '.join(x['flags']) or '-'} | {rbs} | {x['kept']} ({x['kept_with_d']}) | "
                 f"{len(x['R_rules_with_d'])} of {len(x['R_rules'])} |")
    fna = sorted({s for x in aud for s in (x["flagged_not_agent"] or [])})
    if fna:
        L += ["", f"Flagged but not banned (not agent atoms): {', '.join(f'`{s}`' for s in fna)}."]
    rw = [x for x in aud if x["R_rules_with_d"] and x["run"] not in ("noint", "fplain", "clean")]
    if rw:
        L += ["", "R rules with D's label after an intervention:", ""]
        L += [f"- {x['d']} f{x['fold']} {x['rho']} {x['run']}: " + "; ".join(f"`{t}`" for t in x["R_rules_with_d"])
              for x in rw]
    # 6. per fold
    kb = bkey(a.budget)
    L += ["", f"## 6. Per fold (budget {kb} FA/min)", "",
          "| D | rho | f | run | dir | id | clips | R det / onsets | R FA | R+T sys: recall / FA | baseline: recall / "
          "FA | test thr: recall / FA | AP rules / baseline | banned atoms | requested |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(R, key=lambda k: (ds.index(k[0]) if k[0] in ds else 99, rhos.index(k[2]), k[1],
                                      runs_known.index(k[3]))):
        r = R[k]

        def one(key):
            s_ = r["sys"].get(key)
            if s_ is None:
                return None, None
            t = np.sum(list(s_["clips"].values()), 0) if s_["exact"] and s_["clips"] else s_.get("tot", np.zeros(5))
            return rates(t, r["fps"]), s_
        pr_, _s = one("R")
        rt, srt = one(f"RT@{kb}")
        bl, _b = one(f"BL@{kb}")
        bt, _t = one(f"BLT@{kb}")
        L.append(f"| {k[0]} | {k[2]} | {k[1]} | {k[3]} | {r['name']} | {r['id_src']} | {len(r['clips'])} | "
                 + (f"{pr_['det']:.0f} / {pr_['onsets']:.0f} | {f2(pr_['fa'])}" if pr_ else "-- | --")
                 + f" | {(srt['label'] + ': ' + f2(rt['recall']) + ' / ' + f2(rt['fa'])) if rt else '--'}"
                 + f" | {(r['baseline'] + ': ' + f2(bl['recall']) + ' / ' + f2(bl['fa'])) if bl else '--'}"
                 + f" | {(f2(bt['recall']) + ' / ' + f2(bt['fa'])) if bt else '--'}"
                 + f" | {f2(r['ap_rules'], 3)} / {f2(r['ap_gbm'], 3)} | {r['audit']['banned_atoms'] or '-'} | "
                 + ("-" if r["requested"] is None else "yes" if r["requested"] else "no") + " |")
    return "\n".join(L) + "\n"


def render_tex(a, P, ds):
    """Compact booktabs table at --budget (2026-12-15, transposed on request): columns = the systems (rules: no int. /
    ours / clean; GBM: plain / + our ban / clean; Transformer: plain / + our ban), rows = per D recall and FA/min at
    rho 1 and rho 0.9. CIs only with --tex_ci (they stay in r1_table.md)."""
    kb = bkey(a.budget)
    rk = f"RT@{kb}" if a.tex_rules == "RT" else "R"
    cols = [("noint", rk), ("ours", rk), ("clean", rk), ("noint", f"BL@{kb}"), ("gban", f"BL@{kb}"),
            ("clean", f"BL@{kb}"), ("fplain", f"BL@{kb}"), ("fban", f"BL@{kb}"), ("fclean", f"BL@{kb}")]

    def cell(p_, m):
        if p_ is None:
            return "--"
        v = p_[m]
        if v is None or math.isnan(v):
            return "--"
        s = f"{v:.2f}"      # (2026-12-15) cell shade: recall blue on 0-1, FA/min red on 0-3 (capped)
        # one diverging scale for both blocks (the user): good = blue, bad = red, white in between; goodness g in
        # [-1, 1]: recall 0 -> -1, 0.5 -> 0, 1 -> +1; FA/min 0 -> +1, the budget -> 0, >= 3 x budget -> -1
        if m == "recall":
            g = (min(max(v, 0.0), 1.0) - 0.5) / 0.5
        else:
            B = a.budget
            g = (B - v) / B if v <= B else -min((v - B) / (2 * B), 1.0)
        s = f"\\cellcolor{{{'blue' if g >= 0 else 'red'}!{round(abs(g) * 50)}}}" + s
        ci = p_.get(f"ci_{m}")
        if a.tex_ci and ci and all(c is not None and not math.isnan(c) for c in ci):
            s += f" {{\\scriptsize [{ci[0]:.2f}, {ci[1]:.2f}]}}"
        marks = ([] if p_["exact"] else ["\\ast"]) + ([f"{len(p_['folds'])}"] if len(p_["folds"]) < a.folds else [])
        return s + (f"$^{{{','.join(marks)}}}$" if marks else "")
    L = [f"% R1: real-data shortcut benchmark (ROAD++ clips, AV-Stop), scripts/r1_table.py "
         f"({time.strftime('%Y-%m-%d %H:%M')}). Needs booktabs.",
         "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l l ccc ccc ccc}", "\\toprule",
         "& & \\multicolumn{3}{c}{rules} & \\multicolumn{3}{c}{GBM} & \\multicolumn{3}{c}{Transformer} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
         "D & $\\rho$ & " + " & ".join(["plain", "+ our ban", "clean"] * 3) + " \\\\"]
    ds_ = [d for d in ds if any(k[0] == d for k in P)]
    for m, mtxt in (("recall", f"recall at {a.budget:g} FA/min"), ("fa", "FA/min (test)")):
        L += ["\\midrule", f"\\multicolumn{{11}}{{l}}{{\\emph{{{mtxt}}}}} \\\\"]
        for d in ds_:
            cls, lab = D_INFO.get(d, ("", d))
            for rho, rtxt in (("100", "1"), ("90", "0.9")):
                cs = []
                for run, key in cols:
                    e = P.get((d, "nat" if run in NAT_RUNS else rho, run))
                    cs.append(cell((e or {}).get("sys", {}).get(key) if e else None, m))
                L.append(f"{cls + ':' + lab if rho == '100' else ''} & {rtxt} & " + " & ".join(cs) + " \\\\")
    rules_txt = (f"R + timing corrector at {a.budget:g} FA/min (val threshold)" if a.tex_rules == "RT"
                 else "the rules R alone (fixed alarms)")
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{\\textbf{{R1: real-video shortcut benchmark.}} ROAD++ clips, AV-Stop; the test is reversed "
          f"(every positive lacks D, every negative has D); pooled over the folds (by video). Rules: {rules_txt}; GBM and "
          f"Transformer at {a.budget:g} FA/min (val threshold). Plain = trained on the shortcut split without interventions; "
          f"+ our ban = with our no-effect verdict on D (rules: interventions on request; GBM / Transformer: the banned "
          f"atoms removed from the features). Clean = trained on the natural split (the same test in both rho rows). Cell shade: "
          f"one scale for both blocks, blue = good, red = bad, white = recall 0.5 / FA at the budget "
          f"(full colour at recall 0 or 1, FA 0 or $\\geq 3\\times$ the budget). "
          f"$^\\ast$pooled numbers only; $^{{k}}$pooled over $k$ of {a.folds} folds; -- not run.}}",
          "\\label{tab:r1}", "\\end{table}", ""]
    return "\n".join(L)


def render_tex_shortcut(a, P, ds):
    """(2026-12-15, the user) The shortcut table on its own: how many false alarms per minute the shortcut causes
    (plain - clean, at the val threshold of --budget) and how many are left after our no-effect verdict on D
    (+ our ban - clean); recovery = (plain - ban) / (plain - clean). Rules also with the random-ban control."""
    kb = bkey(a.budget)
    rk = f"RT@{kb}" if a.tex_rules == "RT" else "R"
    bl = f"BL@{kb}"
    models = [("rules", rk, "noint", ("ours",), "clean"), ("rules, random ban", rk, "noint", ("rban1", "rban2"), "clean"),
              ("GBM", bl, "noint", ("gban",), "clean"), ("Transformer", bl, "fplain", ("fban",), "fclean")]

    def get(d, rho, run, key, m):
        e = P.get((d, "nat" if run in NAT_RUNS else rho, run))
        p_ = (e or {}).get("sys", {}).get(key) if e else None
        v = None if p_ is None else p_.get(m)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    def shade(txt, g):
        g = max(-1.0, min(1.0, g))
        return f"\\cellcolor{{{'blue' if g >= 0 else 'red'}!{round(abs(g) * 50)}}}{txt}"

    def extra(v):            # extra FA/min: 0 -> full blue, 1 -> white, >= 2 -> full red
        return "--" if v is None else shade(f"{v:+.2f}", 1.0 - v)

    def rec(v):              # recovery: 100 % -> full blue, 50 % -> white, <= 0 % -> full red
        return "--" if v is None else shade(f"{100 * v + 0.0:.0f}\\%".replace("-0\\%", "0\\%"), (v - 0.5) / 0.5)
    L = [f"% R1 shortcut table, scripts/r1_table.py ({time.strftime('%Y-%m-%d %H:%M')}). Needs booktabs, colortbl.",
         "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l l cc cc cc}", "\\toprule",
         "& & \\multicolumn{2}{c}{FA/min caused by the shortcut} & \\multicolumn{2}{c}{left after one no-effect verdict}"
         " & \\multicolumn{2}{c}{recovered} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "D & model & $\\rho = 0.9$ & $\\rho = 1$ & $\\rho = 0.9$ & $\\rho = 1$ & FA & recall \\\\"]
    skipped = []
    for d in [d for d in ds if any(k[0] == d for k in P)]:
        cls, lab = D_INFO.get(d, ("", d))
        e_ = P.get((d, "nat", "clean"))
        if not e_ or len((e_.get("sys", {}).get(rk) or {}).get("folds") or []) < a.folds:
            skipped.append(f"{cls}:{lab}")      # the clean reference must cover every fold
            continue
        L.append("\\midrule")
        for i, (name, key, plain, bans, clean) in enumerate(models):
            cs = []
            for rho in ("90", "100"):
                fp, fc = get(d, rho, plain, key, "fa"), get(d, rho, clean, key, "fa")
                cs.append(extra(None if fp is None or fc is None or bans[0].startswith("rban") else fp - fc))
            for rho in ("90", "100"):
                fc = get(d, rho, clean, key, "fa")
                fb = [get(d, rho, b, key, "fa") for b in bans]
                fb = [x for x in fb if x is not None]
                cs.append(extra(None if not fb or fc is None else sum(fb) / len(fb) - fc))
            for m in ("fa", "recall"):
                xp, xc = get(d, "100", plain, key, m), get(d, "100", clean, key, m)
                xb = [get(d, "100", b, key, m) for b in bans]
                xb = [x for x in xb if x is not None]
                ok = xp is not None and xc is not None and xb and abs(xp - xc) > 1e-9
                cs.append(rec((xp - sum(xb) / len(xb)) / (xp - xc) if ok else None))
            L.append(f"{cls + ':' + lab if i == 0 else ''} & {name} & " + " & ".join(cs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{\\textbf{{R1: one no-effect verdict removes the shortcut from the rules.}} ROAD++ clips, "
          f"AV-Stop, reversed test, pooled over the folds; every model at its val threshold for {a.budget:g} FA/min. "
          f"Caused by the shortcut = FA/min trained on the shortcut split minus FA/min trained on the natural split "
          f"(same test); left = the same after our verdict on D (rules: interventions on request; GBM / "
          f"Transformer: the banned atoms removed from the features); random ban = randomly drawn vehicle stems that do not "
          f"describe D banned instead (mean of 2 seeds; 160--260 atoms vs 400--1800 of the verdict: too few such stems). Recovered at $\\rho = 1$: share of the gap to the natural-split model "
          f"closed by the verdict, for FA/min and recall. Shade: blue = good, red = bad (one scale). -- not run."
          + (f" Not shown yet (clean reference not on every fold): {', '.join(skipped)}." if skipped else "") + "}",
          "\\label{tab:r1-shortcut}", "\\end{table}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
