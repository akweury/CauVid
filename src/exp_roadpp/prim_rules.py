"""Rules over predicates invented from a fixed set of primitives (2026-12-05, the user: the predicates so far are hand
crafted; give a set of primitive principles as background knowledge, invent every predicate from them automatically,
make sure the search space contains the right answers (R1, R3, the red light, car following, yielding), describe many
physical quantities; and on simple levels like L0 / L1 a run must take minutes, not hours).

Replaces the hand-made `bp:` / `av:` predicates; the label atoms stay. Ego rows only (the head is an ego label), CPU.

Primitives (the background knowledge, fixed for every head and dataset):
  objects     the ego (the camera; its own labels only) and the agents per class group (GROUPS): per frame the box
              (h, w, centre x, bottom y, image fractions) and the labels (actions, locations)
  quantities  per agent: h, off = |cx - 0.5| (the ego heads along the image centre line), bottom y; their rates over
              RATE_K frames (looming d ln h / dt, lateral d off / dt); times to reach: tau = 1 / looming (contact, from
              the size alone: no distance or speed needed), tau_lat = off / (-d off / dt) (reaching the centre line);
              per class: the count; the ego: the scene's median looming (its speed; no change of it: that is the brake)
  comparisons q < c / q > c on doubling ladders (H_CUTS, ...: scale-free, not fitted to a dataset); rates: grows /
              shrinks above a ladder value or steady; tau < c seconds (TAU_CUTS)
  labels      every action / location label of the group, and a label family (all labels that start with a label:
              Xing* = Xing | XingFmLft | XingFmRht)
  events      any of the above became true a..b frames ago (RANGES over duration.BINS; gaps <= MIN_OFF joined),
              tracked per agent
  selection   per class group: any agent (exists), the centre agent (its box spans the image centre line, the
              largest such: the one in the ego's path / lane), the largest agent (the nearest); the traffic light:
              the largest. A selected agent's events are its own (its age, not the scene's)
  negation    of the ego's labels, the counts and the "any" label states
  rules       conjunctions of up to --pr_max_len primitive atoms; head: an onset of the ego label --pr_head
Rows: ego frames t; positive: the head's onset lies in [t + 1, t + W] (W = WINDOW frames: predicted 0.1-0.5 s ahead),
the ego not yet in the head label at t; negative: no onset in [t - NEG_BEFORE, t + NEG_AFTER], every NEG_STRIDE-th
frame, kept with probability --pr_neg_keep (weight NEG_STRIDE / keep: the precision is per frame).
Search (packed bit sets): every atom; a beam (--pr_beam rules, chosen by the Wilson lower bound of the train precision
and spread over the onsets: a rule enters if it covers an onset fewer than BEAM_PER_ONSET beam rules cover) extended
by every atom, --pr_children best children per parent, up to --pr_max_len atoms; candidates need >= --pr_min_onsets
train onsets. Kept (no cap on their number): val precision >= --pr_min_prec, >= --pr_min_val_onsets val onsets, then
near copies (Jaccard of the flagged val rows >= --pr_jaccard) and rules a kept subset rule matches in precision dropped.
Test: precision, onset recall, the explained share per brake cause (`brake_causes`, the latest run of the exp), AP of
the rule score (the best val precision of the holding rules) vs a gradient-boosted model on all atoms, the atoms the
kept rules use; self-check: the injected rules written in the primitives (CANONICAL) and whether the kept rules cover
their onsets.

    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_prim_rules/prim_rules.md / .json.
"""
import json
import re
import time
import warnings
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VERSION = "p1"
FPS = 10
GROUPS = {"veh": ("Car", "Bus", "MedVeh", "LarVeh", "EmVeh"), "ped": ("Ped",), "cyc": ("Cyc", "Mobike"),
          "tl": ("TL",)}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
SELECTORS = {"veh": ("any", "centre", "largest"), "ped": ("any", "centre", "largest"),
             "cyc": ("any", "centre", "largest"), "tl": ("largest",)}
H_CUTS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
OFF_CUTS = (0.025, 0.05, 0.1, 0.2, 0.4)
Y_CUTS = (0.55, 0.6, 0.7, 0.8, 0.9)
RATE_K = 10
LOOM_CUTS = (0.05, 0.2)             # |d ln h / dt| per s: the first is the steady band
LAT_CUTS = (0.02, 0.08)             # |d off / dt| image widths per s
TAU_CUTS = (1, 2, 3, 4, 6, 8)
TAU_LAT_CUTS = (1, 2, 4)
COUNT_CUTS = (1, 2, 4, 8)
EGO_LOOM_CUTS = (0.05, 0.1, 0.2, 0.4)
BINS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, None)]   # = duration.BINS
RANGES = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (3, 3), (4, 4)]    # [0-5) [5-10) [10-20) [5-20) [0-20) [20-40) [40-80)
MIN_OFF = 10                        # = duration.MIN_OFF_FRAMES
WINDOW = 5
NEG_BEFORE, NEG_AFTER, NEG_STRIDE = 10, 20, 2
BEAM_PER_ONSET = 3
MIN_LABEL_FRAMES = 20
CANONICAL = {"R1 (injected)": [("ego:AV-Mov", "ped.any:Xing*@[10-20)"), ("ego:AV-Mov", "ped.any:Xing*@[5-20)"),
                               ("ego:AV-Mov", "ped.any:Xing*@[0-20)")],
             "R3 (injected)": [("ego:AV-Mov", "veh.centre:Brake@[5-20)"), ("ego:AV-Mov", "veh.centre:Brake@[0-20)"),
                               ("ego:AV-Mov", "veh.centre:Brake@[5-10)")]}
CAUSE_OF = {"R1 (injected)": "R1 pedestrian (injected)", "R3 (injected)": "R3 lead brakes (injected)"}
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def range_name(i, j):
    a, b = BINS[i][0], BINS[j][1]
    return f"[{a}-{b})" if b is not None else f"[{a}+)"


# ---------------------------------------------------------------- the grammar (names; pure)
GEO = ([f"h>{c}" for c in H_CUTS] + [f"h<{c}" for c in H_CUTS] + [f"off<{c}" for c in OFF_CUTS]
       + [f"off>{c}" for c in OFF_CUTS] + [f"bottom>{c}" for c in Y_CUTS] + [f"bottom<{c}" for c in Y_CUTS]
       + [f"grows>{c}" for c in LOOM_CUTS] + [f"shrinks>{c}" for c in LOOM_CUTS] + ["size_steady"]
       + [f"to_centre>{c}" for c in LAT_CUTS] + [f"from_centre>{c}" for c in LAT_CUTS] + ["lateral_steady"]
       + [f"tau<{c}" for c in TAU_CUTS] + [f"tau_lat<{c}" for c in TAU_LAT_CUTS])


def families(labels):
    """{family name: member labels} of the labels that prefix other labels ("Xing*": Xing, XingFmLft, XingFmRht)."""
    out = {}
    for a in labels:
        mem = [b for b in labels if b.startswith(a) and b != a]
        if mem:
            out[a + "*"] = [a] + mem
    return out


def group_states(vocab_g):
    """State predicate names of one group: GEO, then its labels, then its label families."""
    return GEO + list(vocab_g) + list(families(vocab_g))


def atom_names(vocab, ego_labels):
    """The atom vocabulary (fixed order): per group and selector the states, then their events; the counts; the ego's
    labels and their events, the ego's speed level; the negations."""
    names, neg_of = [], []
    for g, sels in SELECTORS.items():
        st = group_states(vocab.get(g, []))
        nlab = len(vocab.get(g, [])) + len(families(vocab.get(g, [])))
        for s in sels:
            names += [f"{g}.{s}:{n}" for n in st]
            names += [f"{g}.{s}:{n}@{range_name(i, j)}" for n in st for i, j in RANGES]
            if s == "any":
                neg_of += [f"{g}.{s}:{n}" for n in st[len(GEO):len(GEO) + nlab]]
    for g in ("veh", "ped", "cyc"):
        names += [f"{g}.count>={c}" for c in COUNT_CUTS]
        neg_of += [f"{g}.count>={c}" for c in COUNT_CUTS]
    names += [f"ego:{a}" for a in ego_labels] + [f"ego:{a}@{range_name(i, j)}" for a in ego_labels for i, j in RANGES]
    names += [f"ego:speed>{c}" for c in EGO_LOOM_CUTS] + [f"ego:speed<{c}" for c in EGO_LOOM_CUTS]
    neg_of += [f"ego:{a}" for a in ego_labels]
    return names + ["!" + n for n in neg_of], neg_of


# ---------------------------------------------------------------- per agent (numpy, pure)
def run_ages(S):
    """(T, K) bool -> (T, K) int: frames since the current run began (gaps <= MIN_OFF joined), -1 where false."""
    T, K = S.shape
    age = np.full((T, K), -1, dtype=np.int32)
    start = np.zeros(K, dtype=np.int64)
    last = np.full(K, -10 ** 6, dtype=np.int64)
    for t in range(T):
        x = S[t]
        new = x & (t - last > MIN_OFF)
        start[new] = t
        last[x] = t
        age[t, x] = (t - start[x]).astype(np.int32)
    return age


def in_ranges(age):
    """(T, K) ages -> (T, K, len(RANGES)) bool."""
    lo = np.array([BINS[i][0] for i, _j in RANGES])
    hi = np.array([BINS[j][1] if BINS[j][1] is not None else 10 ** 9 for _i, j in RANGES])
    a = age[:, :, None]
    return (a >= lo) & (a < hi)


def agent_quantities(box):
    """(T, 4) boxes (nan: absent) -> dict of (T,) quantities (nan where undefined)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.clip(box[:, 3] - box[:, 1], 1e-4, None)
        h[np.isnan(box[:, 3])] = np.nan
        cx = (box[:, 0] + box[:, 2]) / 2
        off = np.abs(cx - 0.5)
        T = len(box)
        loom, lat = np.full(T, np.nan), np.full(T, np.nan)
        if T > RATE_K:
            loom[RATE_K:] = (np.log(h[RATE_K:]) - np.log(h[:-RATE_K])) / (RATE_K / FPS)
            lat[RATE_K:] = (off[RATE_K:] - off[:-RATE_K]) / (RATE_K / FPS)
        tau = np.where(loom > 0.02, 1.0 / loom, np.inf)
        tau[np.isnan(loom)] = np.nan
        tau_lat = np.where(lat < -0.005, off / -lat, np.inf)
        tau_lat[np.isnan(lat)] = np.nan
    return {"h": h, "off": off, "bottom": box[:, 3], "loom": loom, "lat": lat, "tau": tau, "tau_lat": tau_lat,
            "x1": box[:, 0], "x2": box[:, 2]}


def geo_states(q):
    """(T, len(GEO)) bool of one agent's quantities (nan: false)."""
    h, off, y, lo, la, tau, tl = (q[k] for k in ("h", "off", "bottom", "loom", "lat", "tau", "tau_lat"))
    with np.errstate(invalid="ignore"):
        cols = ([h > c for c in H_CUTS] + [h < c for c in H_CUTS] + [off < c for c in OFF_CUTS]
                + [off > c for c in OFF_CUTS] + [y > c for c in Y_CUTS] + [y < c for c in Y_CUTS]
                + [lo > c for c in LOOM_CUTS] + [lo < -c for c in LOOM_CUTS] + [np.abs(lo) < LOOM_CUTS[0]]
                + [la < -c for c in LAT_CUTS] + [la > c for c in LAT_CUTS] + [np.abs(la) < LAT_CUTS[0]]
                + [tau < c for c in TAU_CUTS] + [tl < c for c in TAU_LAT_CUTS])
    return np.stack(cols, axis=1)


def select_index(qs, present, which):
    """(T,) index of the selected agent per frame (-1: none): "centre" = box spans x = 0.5, the tallest such;
    "largest" = the tallest."""
    T = present.shape[1] if present.ndim == 2 else 0
    if not len(qs):
        return np.full(T, -1)
    H = np.stack([np.nan_to_num(q["h"], nan=-1.0) for q in qs])           # (A, T)
    ok = present.copy()
    if which == "centre":
        x1 = np.stack([np.nan_to_num(q["x1"], nan=9.0) for q in qs])
        x2 = np.stack([np.nan_to_num(q["x2"], nan=-9.0) for q in qs])
        ok &= (x1 < 0.5) & (x2 > 0.5)
    H = np.where(ok, H, -1.0)
    idx = H.argmax(axis=0)
    idx[~ok.any(axis=0)] = -1
    return idx


# ---------------------------------------------------------------- one video (worker)
_G = {}


def _init(labels_json, vocab, ego_labels, head, neg_keep, names):
    _G.update(labels=labels_json, vocab=vocab, ego_labels=ego_labels, head=head, neg_keep=neg_keep, names=names)


def parse_video(data, labels):
    """(T, {uid: {"group", "box" (T, 4), "lab": {label: (T,) bool}}}, ego labels per frame [set])."""
    T = int(data.get("numf") or max(int(f) for f in data["frames"]))
    agents, ego = {}, [set() for _ in range(T)]
    for f, fr in data["frames"].items():
        k = int(f) - 1
        if not 0 <= k < T:
            continue
        for i in fr.get("av_action_ids") or []:
            ego[k].add(labels["av_action_labels"][i])
        for a in fr["annos"].values():
            g = GROUP_OF.get(labels["agent_labels"][a["agent_ids"][0]])
            if g is None:
                continue
            rec = agents.get(a["tube_uid"])
            if rec is None:
                rec = agents[a["tube_uid"]] = {"group": g, "box": np.full((T, 4), np.nan), "lab": {}}
            rec["box"][k] = a["box"]
            for n in [labels["action_labels"][i] for i in a["action_ids"]] + \
                     [labels["loc_labels"][i] for i in a["loc_ids"]]:
                if n not in rec["lab"]:
                    rec["lab"][n] = np.zeros(T, dtype=bool)
                rec["lab"][n][k] = True
    return T, agents, ego


def label_counts(path):
    """Counter((group, label)) of one video's frames (the label vocabulary pass)."""
    data = json.loads(Path(path).read_text())["data"]
    _T, agents, _ego = parse_video(data, _G["labels"])
    out = Counter()
    for rec in agents.values():
        for n, v in rec["lab"].items():
            out[(rec["group"], n)] += int(v.sum())
    return out


def video_atoms(T, agents, ego, vocab, ego_labels):
    """(T, len(names)) bool atoms of one video (the order of `atom_names`)."""
    cols = []
    ego_loom = []
    for g, sels in SELECTORS.items():
        voc = vocab.get(g, [])
        fam = families(voc)
        st_names = group_states(voc)
        recs = [r for r in agents.values() if r["group"] == g]
        qs = [agent_quantities(r["box"]) for r in recs]
        if g != "tl":
            ego_loom += [q["loom"] for q in qs]
        S, E = [], []
        for r, q in zip(recs, qs):
            lab = np.stack([r["lab"].get(n, np.zeros(T, bool)) for n in voc], axis=1) if voc else np.zeros((T, 0), bool)
            fm = (np.stack([lab[:, [voc.index(m) for m in mem]].any(axis=1) for mem in fam.values()], axis=1)
                  if fam else np.zeros((T, 0), bool))
            s = np.concatenate([geo_states(q), lab, fm], axis=1)
            S.append(s)
            E.append(in_ranges(run_ages(s)))
        K = len(st_names)
        present = np.stack([~np.isnan(q["h"]) for q in qs]) if qs else np.zeros((0, T), bool)
        for sel in sels:
            if not recs:
                cols += [np.zeros((T, K), bool), np.zeros((T, K * len(RANGES)), bool)]
                continue
            if sel == "any":
                s_out = np.logical_or.reduce(S)
                e_out = np.logical_or.reduce(E)
            else:
                idx = select_index(qs, present, sel)
                s_out = np.zeros((T, K), bool)
                e_out = np.zeros((T, K, len(RANGES)), bool)
                for a in range(len(recs)):
                    m = idx == a
                    s_out[m] = S[a][m]
                    e_out[m] = E[a][m]
            cols += [s_out, e_out.reshape(T, -1)]
    for g in ("veh", "ped", "cyc"):
        n = sum((~np.isnan(r["box"][:, 3])).astype(int) for r in agents.values() if r["group"] == g)
        n = n if isinstance(n, np.ndarray) else np.zeros(T, int)
        cols.append(np.stack([n >= c for c in COUNT_CUTS], axis=1))
    el = np.stack([np.array([a in ego[t] for t in range(T)]) for a in ego_labels], axis=1) if ego_labels \
        else np.zeros((T, 0), bool)
    cols += [el, in_ranges(run_ages(el)).reshape(T, -1)]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sp = np.nanmedian(np.stack(ego_loom), axis=0) if ego_loom else np.full(T, np.nan)
        cols.append(np.stack([sp > c for c in EGO_LOOM_CUTS] + [sp < c for c in EGO_LOOM_CUTS], axis=1))
    X = np.concatenate(cols, axis=1)
    return X


def head_onsets(ego, head, T):
    """Onset frames (0-based) of the ego label head: runs more than MIN_OFF frames apart, not on the first frame
    (as check_rules.onsets)."""
    frames = [t for t in range(T) if head in ego[t]]
    out, last = [], None
    for f in frames:
        if (last is None or f - last > MIN_OFF) and f > 0:
            out.append(f)
        last = f
    return out


def rows_of(T, onsets, active, neg_keep, rng):
    """(row frames, onset frame per row or -1): positives t in [o - WINDOW, o - 1] with the head not active at t;
    negatives: no onset in [t - NEG_BEFORE, t + NEG_AFTER], head not active, every NEG_STRIDE-th, kept with neg_keep."""
    pos_t, pos_o = [], []
    for o in onsets:
        for t in range(max(0, o - WINDOW), o):
            if not active[t]:
                pos_t.append(t)
                pos_o.append(o)
    near = np.zeros(T, bool)
    for o in onsets:
        near[max(0, o - NEG_AFTER):min(T, o + NEG_BEFORE + 1)] = True
    neg = [t for t in range(0, T, NEG_STRIDE) if not near[t] and not active[t] and rng.random() < neg_keep]
    return np.array(pos_t + neg, dtype=np.int64), np.array(pos_o + [-1] * len(neg), dtype=np.int64)


def process(path):
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = parse_video(data, _G["labels"])
    onsets = head_onsets(ego, _G["head"], T)
    active = np.array([_G["head"] in ego[t] for t in range(T)])
    rng = np.random.default_rng(zlib.crc32(vid.encode()))
    t, o = rows_of(T, onsets, active, _G["neg_keep"], rng)
    X = video_atoms(T, agents, ego, _G["vocab"], _G["ego_labels"])
    if X.shape[1] != len(_G["names"]) - sum(n.startswith("!") for n in _G["names"]):
        raise ValueError(f"{vid}: {X.shape[1]} atoms, vocabulary {len(_G['names'])}")
    return vid, X[t] if len(t) else np.zeros((0, X.shape[1]), bool), t, o, onsets


# ---------------------------------------------------------------- bit sets and search (pure)
def wilson(pos, n, z=1.96):
    """Wilson lower bound of pos / n (arrays; n may be weighted)."""
    pos, n = np.asarray(pos, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, pos / n, 0.0)
        d = 1 + z * z / np.maximum(n, 1e-9)
        lb = (p + z * z / (2 * np.maximum(n, 1e-9)) - z * np.sqrt(p * (1 - p) / np.maximum(n, 1e-9)
                                                                + z * z / (4 * np.maximum(n, 1e-9) ** 2))) / d
    return np.where(n > 0, lb, 0.0)


class Bits:
    """One split: positives (K + 1, P) bool, columns grouped by onset; negatives (K + 1, N8) packed; atom K = true."""

    def __init__(self, X, onset_key, w):
        y = np.array([k is not None for k in onset_key])
        keys = [k for k in onset_key if k is not None]
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        pos = X[y][order]
        self.onsets = sorted(set(keys))
        ix = {k: i for i, k in enumerate(self.onsets)}
        oid = np.array([ix[keys[i]] for i in order], dtype=np.int64)
        self.starts = np.r_[0, np.nonzero(np.diff(oid))[0] + 1] if len(oid) else np.zeros(0, int)
        K = X.shape[1]
        self.P = np.concatenate([pos.T, np.ones((1, len(pos)), bool)], axis=0)
        neg = X[~y]
        self.N = len(neg)
        self.Nb = np.concatenate([np.packbits(neg.T, axis=1), np.packbits(np.ones((1, len(neg)), bool), axis=1)])
        self.K, self.w = K, w

    def masks(self, R):
        """(C, L) atom indices (pad K) -> positives (C, P) bool, negatives (C, N8) packed."""
        p, n = self.P[R[:, 0]], self.Nb[R[:, 0]]
        for j in range(1, R.shape[1]):
            p = p & self.P[R[:, j]]
            n = n & self.Nb[R[:, j]]
        return p, n

    def cover(self, p):
        """(C, P) -> (C, onsets) bool."""
        if p.shape[1] == 0:
            return np.zeros((len(p), 0), bool)
        return np.logical_or.reduceat(p, self.starts, axis=1)

    def stats(self, R, batch=2000):
        """pos rows, neg rows, onsets covered (C, onsets) of rules R."""
        pc, nc, cov = [], [], []
        for b in range(0, len(R), batch):
            p, n = self.masks(R[b:b + batch])
            pc.append(p.sum(1))
            nc.append(LUT[n].sum(1, dtype=np.int64))
            cov.append(self.cover(p))
        if not pc:
            return np.zeros(0), np.zeros(0), np.zeros((0, len(self.onsets)), bool)
        return np.concatenate(pc), np.concatenate(nc), np.concatenate(cov)


def pad(rules, L, K):
    R = np.full((len(rules), L), K, dtype=np.int64)
    for i, r in enumerate(rules):
        R[i, :len(r)] = sorted(r)
    return R


def spread_beam(order, cov, B, per_onset=BEAM_PER_ONSET):
    """Indices (in the given order of preference) of <= B rules, each covering an onset that fewer than per_onset
    chosen rules cover."""
    count = np.zeros(cov.shape[1], int)
    out = []
    for i in order:
        c = cov[i]
        if c.any() and (count[c] < per_onset).any():
            out.append(i)
            count[c] += 1
            if len(out) >= B:
                break
    return out


def search(bits, args, forbid=()):
    """Candidate rules (tuples of atom indices) with >= min_onsets train onsets."""
    K, w, L = bits.K, bits.w, args.pr_max_len
    allowed = np.ones(K, bool)
    allowed[list(forbid)] = False
    singles = [(a,) for a in range(K) if allowed[a]]
    pc, nc, cov = bits.stats(pad(singles, L, K))
    ok = cov.sum(1) >= args.pr_min_onsets
    cands = {singles[i]: (pc[i], nc[i]) for i in np.nonzero(ok)[0]}
    lb = wilson(pc, pc + w * nc)
    level = [singles[i] for i in np.nonzero(ok)[0]]
    level_lb, level_cov = lb[ok], cov[ok]
    for _depth in range(2, L + 1):
        beam = [level[i] for i in spread_beam(np.argsort(-level_lb), level_cov, args.pr_beam)]
        new = set()
        for r in beam:
            p, n = bits.masks(pad([r], L, K))
            p, n = p[0], n[0]
            cpc = (bits.P[:K] & p).sum(1)
            par_pc, par_nc = int(p.sum()), int(LUT[n].sum())
            cand = np.nonzero(allowed & (cpc >= args.pr_min_onsets))[0]
            cand = cand[~np.isin(cand, r)]
            if not len(cand):
                continue
            cnc = LUT[bits.Nb[cand] & n].sum(1, dtype=np.int64)
            keep = (cpc[cand] < par_pc) | (cnc < par_nc)               # adds something
            cand, cnc = cand[keep], cnc[keep]
            clb = wilson(cpc[cand], cpc[cand] + w * cnc)
            for a in cand[np.argsort(-clb)[:args.pr_children]]:
                new.add(tuple(sorted(r + (int(a),))))
        new = [r for r in new if r not in cands]
        if not new:
            break
        pc, nc, cov = bits.stats(pad(new, L, K))
        ok = cov.sum(1) >= args.pr_min_onsets
        level = [new[i] for i in np.nonzero(ok)[0]]
        for i in np.nonzero(ok)[0]:
            cands[new[i]] = (pc[i], nc[i])
        level_lb, level_cov = wilson(pc, pc + w * nc)[ok], cov[ok]
        print(f"[Prim] depth {_depth}: beam {len(beam)}, {len(level)} new candidates")
    return list(cands)


def prune(rules, prec, lb, vpos, vneg, jac):
    """Indices of the kept rules: by lb, dropping a rule whose flagged val rows overlap a kept one's by >= jac
    (Jaccard), or that a kept rule with a subset of its atoms matches in precision (-0.01)."""
    order = np.argsort(-lb, kind="stable")
    kept = []
    sizes = vpos.sum(1) + LUT[vneg].sum(1, dtype=np.int64)
    for i in order:
        if kept:
            k = np.array(kept)
            inter = (vpos[k] & vpos[i]).sum(1) + LUT[vneg[k] & vneg[i]].sum(1, dtype=np.int64)
            union = sizes[k] + sizes[i] - inter
            if (inter >= jac * np.maximum(union, 1)).any():
                continue
            ri = set(rules[i])
            if any(set(rules[j]) < ri and prec[j] >= prec[i] - 0.01 for j in kept):
                continue
        kept.append(i)
    return kept


# ---------------------------------------------------------------- main
def main():
    import glob
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.metrics import average_precision_score

    from src.exp_roadpp import config, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--pr_head", type=str, default="AV-Brake")
    parser.add_argument("--pr_videos", type=int, default=0, help="videos per split at most (0: all)")
    parser.add_argument("--pr_workers", type=int, default=16)
    parser.add_argument("--pr_neg_keep", type=float, default=0.25)
    parser.add_argument("--pr_beam", type=int, default=300)
    parser.add_argument("--pr_children", type=int, default=40)
    parser.add_argument("--pr_max_len", type=int, default=3)
    parser.add_argument("--pr_min_onsets", type=int, default=5, help="train onsets a candidate covers")
    parser.add_argument("--pr_min_prec", type=float, default=0.7, help="val precision of a kept rule")
    parser.add_argument("--pr_min_val_onsets", type=int, default=3)
    parser.add_argument("--pr_jaccard", type=float, default=0.8)
    parser.add_argument("--pr_baseline", type=str, default="True")
    parser.add_argument("--pr_show", type=int, default=60, help="kept rules listed in the report")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    t0 = time.time()
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    paths = {s: [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split[s])[:args.pr_videos or None]
                 if (dataset / "gt" / f"{v}_gt.json").exists()] for s in ("train", "val", "test")}
    ego_labels = [a for a in labels_json["av_action_labels"] if a != args.pr_head]
    # the label vocabulary per group (labels seen on a group in >= MIN_LABEL_FRAMES frames of 300 train videos)
    _init(labels_json, {}, ego_labels, args.pr_head, args.pr_neg_keep, [])
    with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                             initargs=(labels_json, {}, ego_labels, args.pr_head, args.pr_neg_keep, [])) as ex:
        cnt = sum(ex.map(label_counts, paths["train"][:300], chunksize=8), Counter())
    vocab = {g: sorted(n for (gg, n), c in cnt.items() if gg == g and c >= MIN_LABEL_FRAMES) for g in GROUPS}
    names, neg_of = atom_names(vocab, ego_labels)
    K0 = len(names) - len(neg_of)
    pos_of = {n: i for i, n in enumerate(names)}
    neg_src = np.array([pos_of[n] for n in neg_of], dtype=np.int64)
    print(f"[Prim] vocabulary {vocab}; {len(names)} atoms ({len(neg_of)} negations); {time.time() - t0:.0f} s")
    data = {}
    with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                             initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names)) as ex:
        for s in ("train", "val", "test"):
            Xs, keys, rowinfo, n_on = [], [], [], 0
            for vid, X, t, o, onsets in ex.map(process, paths[s], chunksize=4):
                Xs.append(X)
                keys += [(vid, int(x)) if x >= 0 else None for x in o]
                rowinfo += [(vid, int(x)) for x in t]
                n_on += len(onsets)
            X = np.concatenate(Xs) if Xs else np.zeros((0, K0), bool)
            X = np.concatenate([X, ~X[:, neg_src]], axis=1)
            data[s] = {"X": X, "keys": keys, "rows": rowinfo, "onsets_all": n_on}
            print(f"[Prim] {s}: {len(paths[s])} videos, {len(X)} rows ({sum(k is not None for k in keys)} positive), "
                  f"{n_on} onsets; {time.time() - t0:.0f} s")
    w = NEG_STRIDE / args.pr_neg_keep
    bits = {s: Bits(d["X"], d["keys"], w) for s, d in data.items()}
    t_ex = time.time() - t0
    rules = search(bits["train"], args)
    t_se = time.time() - t0 - t_ex
    print(f"[Prim] {len(rules)} candidates; search {t_se:.0f} s")
    L, K = args.pr_max_len, len(names)
    R = pad(rules, L, K)
    vb = bits["val"]
    vpc, vnc, vcov = vb.stats(R)
    vprec = vpc / np.maximum(vpc + w * vnc, 1e-9)
    tpc, tnc, tcov_train = bits["train"].stats(R)
    ok = (vprec >= args.pr_min_prec) & (vcov.sum(1) >= args.pr_min_val_onsets)
    idx = np.nonzero(ok)[0]
    vp, vn = vb.masks(R[idx]) if len(idx) else (np.zeros((0, vb.P.shape[1]), bool), np.zeros((0, vb.Nb.shape[1]), np.uint8))
    kept = idx[prune([rules[i] for i in idx], vprec[idx], wilson(vpc[idx], vpc[idx] + w * vnc[idx]), vp, vn,
                     args.pr_jaccard)] if len(idx) else np.zeros(0, int)
    print(f"[Prim] val: {int(ok.sum())} rules pass, {len(kept)} kept after near copies")
    text = lambda r: " & ".join(names[a] for a in sorted(r, key=lambda a: names[a]))
    # test
    tb = bits["test"]
    Rk = R[kept]
    xpc, xnc, xcov = tb.stats(Rk)
    conf = vprec[kept]
    causes = {}
    bc = sorted(glob.glob(str(args.output_dir / "sync" / "*_brake_causes" / "brake_causes.json")))
    if bc:
        for r in json.loads(Path(bc[-1]).read_text())["rows"]:
            causes[(r["vid"], int(r["onset"]) - 1)] = r["category"]

    def cause(key):
        vid, o = key
        for d in (0, -1, 1, -2, 2):
            if (vid, o + d) in causes:
                return causes[(vid, o + d)]
        return "unknown"
    tcause = [cause(k) for k in tb.onsets]
    covered = xcov.any(0) if len(kept) else np.zeros(len(tb.onsets), bool)
    by_cause = defaultdict(lambda: [0, 0])
    for c, v in zip(tcause, covered):
        by_cause[c][0] += 1
        by_cause[c][1] += int(v)
    # rule score AP on the test rows (positives, then negatives; weights)
    p_all, n_all = tb.masks(Rk) if len(kept) else (np.zeros((0, tb.P.shape[1]), bool), np.zeros((0, tb.Nb.shape[1]), np.uint8))
    n_unp = np.unpackbits(n_all, axis=1)[:, :tb.N].astype(bool) if len(kept) else np.zeros((0, tb.N), bool)
    score = np.concatenate([(p_all * conf[:, None]).max(0) if len(kept) else np.zeros(tb.P.shape[1]),
                            (n_unp * conf[:, None]).max(0) if len(kept) else np.zeros(tb.N)])
    y_t = np.r_[np.ones(tb.P.shape[1]), np.zeros(tb.N)]
    sw = np.r_[np.ones(tb.P.shape[1]), np.full(tb.N, w)]
    ap_rules = float(average_precision_score(y_t, score, sample_weight=sw)) if tb.N and tb.P.shape[1] else float("nan")
    prec_rules = float((score[y_t == 1] > 0).sum() / max((score[y_t == 1] > 0).sum() + w * (score[y_t == 0] > 0).sum(), 1e-9))
    ap_gbm = float("nan")
    if args.pr_baseline == "True":
        from sklearn.ensemble import HistGradientBoostingClassifier
        tr = data["train"]
        ytr = np.array([k is not None for k in tr["keys"]])
        keep_cols = np.nonzero(tr["X"][ytr].sum(0) >= 5)[0]
        m = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        m.fit(tr["X"][:, keep_cols].astype(np.uint8), ytr, sample_weight=np.where(ytr, 1.0, w))
        te = data["test"]
        yte = np.array([k is not None for k in te["keys"]])
        ap_gbm = float(average_precision_score(yte, m.predict_proba(te["X"][:, keep_cols].astype(np.uint8))[:, 1],
                                               sample_weight=np.where(yte, 1.0, w)))
    # self-check: the injected rules in the primitives
    canon = []
    for nm, variants in CANONICAL.items():
        cidx = [i for i, c in enumerate(tcause) if c == CAUSE_OF[nm]]
        for v in variants:
            # a family exists only if the data show its variants: else the plain label (Xing* -> Xing)
            v = tuple(a if a in pos_of else a.replace("*", "") for a in v)
            if not all(a in pos_of for a in v):
                canon.append({"rule": nm, "form": " & ".join(v), "missing": [a for a in v if a not in pos_of]})
                continue
            r = tuple(pos_of[a] for a in v)
            Rc = pad([r], L, K)
            res = {"rule": nm, "form": " & ".join(v)}
            for s in ("train", "val", "test"):
                pc_, nc_, cv_ = bits[s].stats(Rc)
                res[s] = {"precision": float(pc_[0] / max(pc_[0] + w * nc_[0], 1e-9)), "onsets": int(cv_[0].sum())}
            res["cause_onsets_covered"] = (int(tb.stats(Rc)[2][0][cidx].sum()), len(cidx))
            res["kept"] = any(set(rules[i]) == set(r) for i in kept)
            canon.append(res)
        if cidx and len(kept):
            best = int(np.argmax(xcov[:, cidx].sum(1)))
            canon.append({"rule": nm, "best kept rule": text(rules[kept[best]]),
                          "its cause onsets": (int(xcov[best, cidx].sum()), len(cidx)),
                          "all kept rules": (int(covered[cidx].sum()), len(cidx))})
    # atoms used by the kept rules
    use, use_on = Counter(), Counter()
    kind = lambda n: re.sub(r"(>=|[<>])[0-9.]+$", "", n.lstrip("!").split("@")[0])
    for j, i in enumerate(kept):
        for a in rules[i]:
            use[names[a]] += 1
            use_on[names[a]] += int(xcov[j].sum())
    kinds = Counter()
    for n, c in use.items():
        kinds[kind(n)] += c
    t_all = time.time() - t0
    # report
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    ref = {"sumo_ped_l0s": "0.55 (best hand-made iteration: onset)", "sumo_ped_l1": "0.59 (base / onset+geosize / bp onsets)"}
    md = [f"# Rules over primitive predicates {VERSION} ({args.exp}, head {args.pr_head})", "",
          f"Atoms: {len(names)} ({len(neg_of)} negations) from the primitives; label vocabulary {vocab}.", "",
          f"Rows: train {len(data['train']['X'])}, val {len(data['val']['X'])}, test {len(data['test']['X'])}; onsets "
          f"with rows train {len(bits['train'].onsets)}, val {len(vb.onsets)}, test {len(tb.onsets)}. Time: extraction "
          f"{t_ex:.0f} s, search {t_se:.0f} s, total {t_all:.0f} s.", "",
          f"Candidates {len(rules)}; pass val (precision >= {args.pr_min_prec}, >= {args.pr_min_val_onsets} onsets) "
          f"{int(ok.sum())}; kept {len(kept)}.", "",
          "## Test", "",
          f"Kept rules together: precision {f3(prec_rules)}, onset recall {f3(float(covered.mean()) if len(covered) else float('nan'))}; "
          f"AP of the rule score {f3(ap_rules)} vs gradient-boosted model on all atoms {f3(ap_gbm)}.", "",
          f"Explained share of the test onsets by cause (hand-made predicates, best overall: {ref.get(args.exp, '-')}):", "",
          "| cause | test onsets | explained |", "|---|---|---|"]
    md += [f"| {c} | {n} | {k / n:.2f} ({k}) |" for c, (n, k) in sorted(by_cause.items(), key=lambda x: -x[1][0])]
    md += [f"| **all** | {len(covered)} | {covered.mean() if len(covered) else 0:.2f} ({int(covered.sum())}) |", "",
           "## Self-check: the injected rules written in the primitives", "",
           "| rule | form | train P (onsets) | val P (onsets) | test P (onsets) | its cause's test onsets covered | kept |",
           "|---|---|---|---|---|---|---|"]
    for c in canon:
        if "form" in c and "missing" in c:
            md.append(f"| {c['rule']} | {c['form']} | missing atoms {c['missing']} | | | | |")
        elif "form" in c:
            md.append(f"| {c['rule']} | {c['form']} | " + " | ".join(
                f"{c[s]['precision']:.2f} ({c[s]['onsets']})" for s in ("train", "val", "test"))
                      + f" | {c['cause_onsets_covered'][0]}/{c['cause_onsets_covered'][1]} | {c['kept']} |")
    md.append("")
    for c in canon:
        if "best kept rule" in c:
            md.append(f"- {c['rule']}: best kept rule on its onsets `{c['best kept rule']}` covers "
                      f"{c['its cause onsets'][0]}/{c['its cause onsets'][1]}; all kept rules "
                      f"{c['all kept rules'][0]}/{c['all kept rules'][1]}")
    md += ["", f"## Kept rules (by test onsets; first {args.pr_show})", "",
           "| # | rule | val P | test P | test onsets | main causes |", "|---|---|---|---|---|---|"]
    order = np.argsort(-xcov.sum(1)) if len(kept) else []
    for rank, j in enumerate(order[:args.pr_show]):
        i = kept[j]
        cs = Counter(tcause[o] for o in np.nonzero(xcov[j])[0])
        tot = sum(cs.values())
        main = ", ".join(f"{c} {v / tot:.0%}" for c, v in cs.most_common(2)) if tot else "-"
        tp = xpc[j] / max(xpc[j] + w * xnc[j], 1e-9)
        md.append(f"| {rank + 1} | {text(rules[i])} | {vprec[i]:.2f} | {tp:.2f} | {int(xcov[j].sum())} | {main} |")
    md += ["", "## Discovered predicates: primitive kinds used by the kept rules", "",
           "| kind (group.selector:primitive) | uses |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in kinds.most_common(30)]
    md += ["", "Top atoms (uses, test onsets of their rules):", ""]
    md += [f"- {n}: {use[n]} rules, {use_on[n]} onsets" for n, _ in use.most_common(30)]
    out = config.sync_dir(args, "prim_rules")
    (out / "prim_rules.md").write_text("\n".join(md) + "\n")
    with open(out / "prim_rules.json", "w") as fh:
        json.dump({"version": VERSION, "vocab": vocab, "n_atoms": len(names), "by_cause": dict(by_cause),
                   "ap_rules": ap_rules, "ap_gbm": ap_gbm, "precision": prec_rules, "canonical": canon,
                   "kept": [{"rule": text(rules[kept[j]]), "val_precision": float(vprec[kept[j]]),
                             "test_onsets": int(xcov[j].sum())} for j in range(len(kept))],
                   "time_s": {"extraction": t_ex, "search": t_se, "total": t_all}}, fh, indent=1, default=str)
    print("\n".join(md))
    print(f"[Prim] {out}/prim_rules.md / .json")


if __name__ == "__main__":
    main()
