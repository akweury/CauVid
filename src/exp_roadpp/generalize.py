"""Rule generalization: a layer on top of the sparse rules (2026-12-04, the user). The rule search stays as it is
(fine-grained atoms, many near-equal rules); this layer widens every selected rule along its atoms' families and
reads off where each rule's range ends. Per literal of a selected rule, with the rule's other literals fixed
(the context), on the val videos:

  1. label family (left / right): the literal's siblings at the same age range (Ped:XingFmLft <-> XingFmRht <-> Xing;
     a vehicle class <-> the other motor classes). Each sibling's precision in the context against the rule's own
     (p_ref) and against the context's base rate:
       same     >= min_onsets onsets and precision >= p_ref - eps          -> merged (disjunction)
       below    the Wilson upper bound of its precision < the context's base rate (the opposite effect)
       base     enough data, neither (no effect of its own)
       undet.   < min_rows rows and < min_onsets onsets
     relation: symmetric (every sibling with data is `same`), complementary (some `below`), one-sided (none `same`),
     partly symmetric, undetermined. A negation is never inferred across siblings: !XingFmLft is not XingFmRht.
  2. time profile (one range or several): the (merged) literal at each elementary age bin of `duration.BINS`
     (0-5, 5-10, 10-20, 20-40, 40-80, 80+ frames, 10 fps); the bins are segmented into runs of homogeneous precision
     (binomial likelihood, BIC penalty per segment, dynamic programming); a segment is in (onsets >= min_onsets,
     precision >= p_ref - eps), out (enough data, lower) or undetermined; the ranges = the maximal runs of in
     segments (undetermined / empty bins between two in segments are bridged). Several ranges stay several.
  3. substitutes (literals without a family or ages, e.g. av:AV-Mov / av:speed_medium / !av:AV-Stop): the literals s
     such that a candidate rule of the rule-lab run is exactly (the rule's other literals + s); merged when `same`.
v2 (2026-12-04, after the first run merged unrelated literals): 0. a literal the rule does not need (the rule without
it keeps precision >= p_ref - eps) is dropped first; 3. a substitute must be a synonym: the same scope and about the
same rows in the context (Jaccard >= --gen_jaccard), else it is another condition and stays out; eps 0.1 -> 0.05;
after the deduplication a generalized rule whose val onsets are >= 90% flagged by a more general one (at least as many
onsets, precision >= its own - eps) is dropped (`drop_subsumed`).
v3 (2026-12-04, v2 kept narrow val-optimistic rules and widened on few onsets): every change (drop, sibling or
substitute merge, age range = the union of BIC segments chosen, subsumption) is kept only if the rule's `score`
(Wilson lower bound over its onsets) does not fall; eps only labels the siblings / substitutes.
The generalized rules (a conjunction of disjunctions) are deduplicated, selected again by the sparse greedy cover
(`sparse_rules.greedy_cover`, the same settings) and evaluated on test next to the original sparse rules.

    ./run_roadpp_docker.sh --gpu 1 --generalize -- --exp sumo_ped_l0s --machine dgx-jing --shape_phases True \\
        --num_epochs 100 --run_id 20261204-l0sdur_lab --durations True --duration_labels ... --gen_rules '*_l0sdur'
Reads the newest <output_dir>/sync/*_sparse_rules_*/sparse_rules.json of those rules; writes
<output_dir>/sync/<time>_generalize/generalize.md / .json.
"""
import glob
import json
import math
import re
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import (config, duration, rtpt_utils, rule_lab, rule_paper, sparse_rules, step05, step05_mine,
                            utils_data, utils_pipe)
from src.exp_roadpp.baselines import atom_former

LABEL_FAMILIES = (("Xing", "XingFmLft", "XingFmRht"),)
CLASS_FAMILIES = (("Car", "MedVeh", "LarVeh", "Bus", "Mobike"),)
NB = len(duration.BINS)
WHOLE = (0, NB - 1)
RANGE_OF = {duration.range_name(i, j): (i, j) for i, j in duration.ranges()}
LIT = re.compile(r"^(!?)([^:\[\]()!]+):([^\[\]()]+?)(\[[0-9]+(?:-[0-9]+|\+)\))?(\(.*)$")
MIN_ROWS = 20           # rows a sibling / segment needs to count as "enough data" without min_onsets onsets


# ---------------------------------------------------------------- pure functions (numpy, unit-testable)
def parse(text):
    """{"neg", "cls", "label", "range" ((i, j) bins; WHOLE for a plain label), "suffix"} or None."""
    m = LIT.match(text)
    if not m:
        return None
    neg, cls, label, rng, suffix = m.groups()
    if rng is not None and rng not in RANGE_OF:
        return None
    return {"neg": neg, "cls": cls, "label": label, "range": RANGE_OF[rng] if rng else WHOLE, "suffix": suffix}


def compose(p, cls=None, label=None, rng=None):
    """The literal text of p with another class / label / range."""
    rng = p["range"] if rng is None else rng
    r = "" if rng == WHOLE else duration.range_name(*rng)
    return f"{p['neg']}{cls or p['cls']}:{label or p['label']}{r}{p['suffix']}"


def family(x, families):
    for f in families:
        if x in f:
            return f
    return (x,)


def siblings(p):
    """[(class, label)] of p's family but p itself."""
    return [(c, l) for c in family(p["cls"], CLASS_FAMILIES) for l in family(p["label"], LABEL_FAMILIES)
            if (c, l) != (p["cls"], p["label"])]


def stats(mask, y, ev):
    rows = int(mask.sum())
    hits = int(y[mask].sum())
    e = ev[mask]
    return {"rows": rows, "hits": hits, "precision": hits / rows if rows else float("nan"),
            "onsets": int(len(np.unique(e[e >= 0])))}


def wilson_ub(hits, n):
    return 1 - sparse_rules.wilson_lb(n - hits, n) if n else 1.0


def status(s, p_ref, base, eps, min_onsets, test_below=True):
    """same / below / base / undet. (module doc) of a sibling or segment's stats s."""
    if s["onsets"] >= min_onsets and s["precision"] >= p_ref - eps:
        return "same"
    if s["rows"] >= MIN_ROWS and test_below and wilson_ub(s["hits"], s["rows"]) < base:
        return "below"
    if s["rows"] >= MIN_ROWS or s["onsets"] >= min_onsets:
        return "base"
    return "undet."


def relation(states):
    data = [s for s in states if s != "undet."]
    if not data:
        return "undetermined"
    if all(s == "same" for s in data):
        return "symmetric"
    if "below" in data:
        return "complementary"
    return "partly symmetric" if "same" in data else "one-sided"


def _ll(h, n):
    out = 0.0
    if 0 < h:
        out += h * math.log(h / n)
    if h < n:
        out += (n - h) * math.log(1 - h / n)
    return out


def segment(hits, rows):
    """[(first bin, last bin)] runs of homogeneous precision over the non-empty bins (empty bins: not covered):
    the segmentation of the most likelihood (binomial, one rate per segment) minus a BIC penalty of
    0.5 log(total rows) per segment, by dynamic programming."""
    idx = [b for b in range(len(rows)) if rows[b] > 0]
    if not idx:
        return []
    pen = 0.5 * math.log(max(sum(rows), 2))
    n = len(idx)
    best = [0.0] + [math.inf] * n
    cut = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j):
            h = sum(hits[idx[k]] for k in range(i, j))
            r = sum(rows[idx[k]] for k in range(i, j))
            c = best[i] - _ll(h, r) + pen
            if c < best[j]:
                best[j], cut[j] = c, i
    segs, j = [], n
    while j > 0:
        i = cut[j]
        segs.append((idx[i], idx[j - 1]))
        j = i
    return segs[::-1]


def ranges_of(units):
    """Maximal runs of in-units bridged over undetermined / empty ones: [(first bin, last bin)].
    units: [(first bin, last bin, state)] in bin order (state: same / below / base / undet. / empty)."""
    out, run, pend = [], None, None
    for a, b, s in units:
        if s == "same":
            run = (run[0] if run else a, b)
            pend = None
        elif s in ("undet.", "empty"):
            if run:
                pend = b
        else:
            if run:
                out.append(run)
            run = pend = None
    if run:
        out.append(run)
    return out


# ---------------------------------------------------------------- generalization of one rule (numpy columns)
class Columns:
    """Literal columns of one head's rows: col(text) -> bool array or None (not in the vocabulary)."""

    def __init__(self, data, pos):
        self.data, self.pos = data, pos

    def col(self, text):
        k = self.pos.get(text)
        return None if k is None else self.data["lits"][:, k]

    def group(self, texts):
        out = np.zeros(len(self.data["y"]), bool)
        for t in texts:
            c = self.col(t)
            if c is not None:
                out |= c
        return out

    def rule(self, groups):
        out = np.ones(len(self.data["y"]), bool)
        for g in groups:
            out &= self.group(g)
        return out


def scope_of(text):
    """The scope of a literal text ("own", "other", a role) or None."""
    m = re.search(r"\(([^()]+)\)@\d+$", text)
    return m.group(1) if m else None


def jaccard(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


def score(s):
    """v3 (2026-12-04): the Wilson lower bound of a rule's precision over its independent episodes, `onsets` hits
    of onsets / precision firings (the episode count of `step05_mine.shrunk_confidence`; the rows of one onset are
    not independent). Every change of a rule (drop, merge, widen, subsume) is kept only if it does not lower this:
    a narrow rule's val precision of 1.00 on 23 onsets (bound ~0.86) loses to 0.957 on 108 (bound ~0.91), a widening
    that adds 13 onsets at a lower precision loses."""
    if not s["rows"] or not s["onsets"] or not s["precision"] > 0:
        return 0.0
    return float(sparse_rules.wilson_lb(s["onsets"], s["onsets"] / s["precision"]))


def choose_segments(n_seg, union):
    """The non-empty subset of range(n_seg) whose union(subset) -> stats scores best (ties: more onsets)."""
    best, best_key = (), None
    for m in range(1, 2 ** n_seg):
        idx = tuple(k for k in range(n_seg) if m >> k & 1)
        st = union(idx)
        key = (score(st), st["onsets"])
        if best_key is None or key > best_key:
            best, best_key = idx, key
    return best


def generalize_rule(text, C, subs, eps, min_onsets, min_jaccard=0.5):
    """(groups [[literal texts]], report) of one rule (module doc): first the literals the rule does not need are
    dropped, then the others widened in turn; every step kept only if the rule's `score` does not fall (v3). The
    states same / below / base / undet. (eps) only describe the siblings and substitutes."""
    y, ev = C.data["y"].astype(bool), C.data["ev"]
    lits = text.split(" & ")
    groups = [[t] for t in lits]
    st0 = stats(C.rule(groups), y, ev)
    p_ref = st0["precision"]
    rep = {"rule": text, "val": st0, "val_score": score(st0), "literals": [], "dropped": []}
    live = lambda skip=None: [g for k, g in enumerate(groups) if g is not None and k != skip]
    for i in sorted(range(len(lits)), key=lambda i: parse(lits[i]) is not None):   # non-family literals first
        if len(live()) < 2:
            break
        s = stats(C.rule(live(i)), y, ev)
        if score(s) >= score(stats(C.rule(live()), y, ev)):
            groups[i] = None
            rep["dropped"].append({"literal": lits[i], "without": s, "score": score(s)})
    order = sorted([i for i in range(len(lits)) if groups[i] is not None],
                   key=lambda i: parse(lits[i]) is None)                      # family / age literals first
    for i in order:
        t = lits[i]
        ctx = C.rule(live(i))
        base = stats(ctx, y, ev)
        lr = {"literal": t, "context": base}
        p = parse(t)
        members = [(p["cls"], p["label"])] if p else []
        in_ctx = lambda texts: stats(ctx & C.group(texts), y, ev)
        if p and not p["neg"]:
            sib = []
            for c, l in siblings(p):
                col = C.col(compose(p, c, l))
                if col is None:
                    continue
                s = stats(ctx & col, y, ev)
                s.update(literal=compose(p, c, l), state=status(s, p_ref, base["precision"], eps, min_onsets))
                sib.append(s)
            for s in sorted(sib, key=lambda s: -(s["precision"] if s["rows"] else -1)):
                if s["onsets"] < min_onsets:
                    continue
                cur = in_ctx([compose(p, c, l) for c, l in members])
                c, l = parse(s["literal"])["cls"], parse(s["literal"])["label"]
                trial = in_ctx([compose(p, a, b) for a, b in members + [(c, l)]])
                s["merge_score"] = score(trial)
                if score(trial) >= score(cur):
                    members.append((c, l))
                    s["merged"] = True
            if sib:
                lr["family"] = {"siblings": sib, "relation": relation([s["state"] for s in sib])}
        timed = p and not p["neg"] and any(C.col(compose(p, c, l, (0, 0))) is not None for c, l in members)
        if timed:
            masks = [ctx & C.group([compose(p, c, l, (b, b)) for c, l in members]) for b in range(NB)]
            hits = [int(y[m].sum()) for m in masks]
            rows = [int(m.sum()) for m in masks]
            bins = [{"bin": duration.range_name(b, b), **stats(masks[b], y, ev)} for b in range(NB)]
            segs = segment(hits, rows)
            seg_mask = lambda idx: np.any([masks[b] for k in idx for b in range(segs[k][0], segs[k][1] + 1)], axis=0)
            chosen = choose_segments(len(segs), lambda idx: stats(seg_mask(idx), y, ev)) if segs else ()
            units = []
            covered = {b for a, z in segs for b in range(a, z + 1)}
            for b in range(NB):
                if b not in covered:
                    units.append({"bins": (b, b), **stats(masks[b], y, ev), "state": "empty"})
            for k, (a, z) in enumerate(segs):
                st = stats(seg_mask((k,)), y, ev)
                units.append({"bins": (a, z), **st, "score": score(st), "state": "same" if k in chosen else "out"})
            units.sort(key=lambda u: u["bins"][0])
            rngs = ranges_of([(u["bins"][0], u["bins"][1], u["state"]) for u in units])
            lr["time"] = {"bins": bins, "segments": units, "ranges": [duration.range_name(a, b) if (a, b) != WHOLE
                                                                      else "any age" for a, b in rngs],
                          "score": score(stats(seg_mask(chosen), y, ev)) if chosen else 0.0}
            new = [compose(p, c, l, r) for c, l in members for r in rngs] if rngs else []
            new = [x for x in new if C.col(x) is not None]
            groups[i] = new or [compose(p, c, l) for c, l in members if C.col(compose(p, c, l)) is not None]
        elif p and members[1:]:
            groups[i] = [compose(p, c, l) for c, l in members if C.col(compose(p, c, l)) is not None]
        else:
            # Substitutes: synonyms only (v2): the same scope and about the same rows in the context (Jaccard >=
            # min_jaccard); an equally precise literal on other rows is another condition (`Car:Brake(other)` for
            # `av:speed_medium`) and stays out. v3: merged only if the rule's score does not fall.
            others = frozenset(lits[:i] + lits[i + 1:])
            cand = sorted({s for body in subs for s in body - others if body - {s} == others and s != t})[:12]
            sub = []
            own_rows = ctx & C.col(t)
            for s_t in cand:
                col = C.col(s_t)
                if col is None:
                    continue
                s = stats(ctx & col, y, ev)
                j = jaccard(own_rows, ctx & col)
                st = status(s, p_ref, base["precision"], eps, min_onsets)
                if scope_of(s_t) != scope_of(t):
                    st = "other scope"
                elif j < min_jaccard:
                    st = "other rows"
                s.update(literal=s_t, state=st, jaccard=j)
                sub.append(s)
            for s in sorted(sub, key=lambda s: -s["precision"] if s["rows"] else 1):
                if s["state"] in ("other scope", "other rows") or s["onsets"] < min_onsets:
                    continue
                trial = in_ctx(groups[i] + [s["literal"]])
                s["merge_score"] = score(trial)
                if score(trial) >= score(in_ctx(groups[i])):
                    groups[i].append(s["literal"])
                    s["merged"] = True
            if sub:
                lr["substitutes"] = sub
        lr["group"] = list(groups[i])
        rep["literals"].append(lr)
    groups = live()
    rep["generalized"] = " & ".join("(" + " | ".join(g) + ")" if len(g) > 1 else g[0] for g in groups)
    rep["val_generalized"] = stats(C.rule(groups), y, ev)
    rep["val_generalized_score"] = score(rep["val_generalized"])
    return groups, rep


def drop_subsumed(gl, C, eps, share=0.9):
    """The generalized rules but those subsumed by another one (2026-12-04 v2; v3: by `score`): rule A goes if
    >= share of its val onsets are flagged by a rule B with at least as many onsets and a score >= A's (ties: fewer
    literals stay). Returns (kept, [(A text, B text)])."""
    y, ev = C.data["y"].astype(bool), C.data["ev"]
    info = []
    for g in gl:
        m = C.rule(g["groups"])
        e = ev[m]
        info.append((set(np.unique(e[e >= 0]).tolist()), score(stats(m, y, ev)), len(g["groups"])))
    gone, pairs = set(), []
    for a, (oa, pa, la) in enumerate(info):
        for b, (ob, pb, lb) in enumerate(info):
            if a == b or b in gone or not oa:
                continue
            if len(oa & ob) >= share * len(oa) and len(ob) >= len(oa) and pb >= pa and \
                    (len(ob) > len(oa) or lb < la or (lb == la and b < a)):
                gone.add(a)
                pairs.append((gl[a]["text"], gl[b]["text"]))
                gl[b]["from"] = sorted(set(gl[b]["from"]) | set(gl[a]["from"]))
                break
    return [g for k, g in enumerate(gl) if k not in gone], pairs


def needed_texts(text, pos, subs):
    """Every literal text the generalization of a rule may read (to collect their columns once)."""
    out = set()
    lits = text.split(" & ")
    for i, t in enumerate(lits):
        out.add(t)
        p = parse(t)
        if p:
            for c, l in [(p["cls"], p["label"])] + siblings(p):
                out.update(compose(p, c, l, r) for r in list(RANGE_OF.values()) + [WHOLE])
        others = frozenset(lits[:i] + lits[i + 1:])
        out.update(s for body in subs for s in body - others if body - {s} == others)
    return {t for t in out if t in pos}


# ---------------------------------------------------------------- main (server)
def literal_texts(ext, rule_net, names):
    """Text of every literal of the rule net and its derived literals (`step05_mine.literal_text`, one scan)."""
    tab = rule_lab.literal_table(rule_net)
    scopes = ["own", "other", *rule_net.roles]
    out = []
    for m in range(ext.num_literals):
        t = ext.text_of(m)
        if t is None:
            info = tab[m]
            scope = scopes[info["scope"]]
            if info["kind"] in ("G", "!G"):
                t = f"{'!' if info['kind'] == '!G' else ''}veh:{info['group']}({scope})@{info['j']}"
            else:
                t = f"{'!' if info['kind'] == '!X' else ''}{names[info['atom']]}({scope})@{info['j']}"
        out.append(t)
    return out


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--gen_rules", type=str, required=True, help="rule-lab result stem of the sparse run")
    parser.add_argument("--gen_sparse", type=str, default="", help="sparse_rules.json (empty: the newest of gen_rules)")
    parser.add_argument("--gen_jaccard", type=float, default=0.5, help="row overlap a substitute needs")
    parser.add_argument("--gen_eps", type=float, default=0.05, help="precision a merge may lose against the rule")
    parser.add_argument("--gen_min_onsets", type=int, default=5, help="val onsets a sibling / segment needs")
    parser.add_argument("--sp_precision", type=float, default=0.5)
    parser.add_argument("--sp_min_onsets", type=int, default=10)
    parser.add_argument("--sp_max_overlap", type=float, default=0.8)
    parser.add_argument("--sp_max_rules", type=int, default=20)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    sparse_file = args.gen_sparse
    if not sparse_file:
        cands = [f for f in glob.glob(str(args.output_dir / "sync" / "*_sparse_rules_*" / "sparse_rules.json"))
                 if json.load(open(f))["args"]["sp_rules"] == args.gen_rules]
        if not cands:
            raise FileNotFoundError(f"no sparse_rules.json of {args.gen_rules} in {args.output_dir}/sync")
        sparse_file = sorted(cands)[-1]                    # the folders begin with the time
    sparse = json.load(open(sparse_file))["heads"]
    print(f"[Gen] sparse rules {sparse_file}: " + ", ".join(f"{h} {len(v['rules'])}" for h, v in sparse.items()))

    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)            # its row layout (`step05._video_rows`)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.gen_rules}.rules.pt")))
    if not files:
        raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.gen_rules}.rules.pt")
    rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
    derived = rule_lab.Derived(rule_net, names)
    scorer = rule_paper.RuleScorer(files, rule_net, derived, 1, device)
    ext = rule_lab.ExtModel(rule_net, derived, True)
    texts = literal_texts(ext, rule_net, names)
    pos_all = {t: m for m, t in enumerate(texts)}
    pad = int(torch.load(files[0], map_location="cpu")["num_literals"])
    head_mask = training_data["target_heads"].to(device)
    heads = [names.index(h) for h in sparse if h in names and sparse[h]["rules"]]
    # Candidate pool per head (substitutes): the literal sets of the positive rules.
    subs, need = {}, {}
    for h in heads:
        r_h = torch.nonzero((scorer.head == h) & (scorer.weight > rule_lab.DROP_WEIGHT)).flatten().tolist()
        subs[h] = {frozenset(texts[m] for m, g in zip(scorer.body[r].tolist(), scorer.gate[r].tolist())
                             if m < pad and g >= rule_lab.DROP_GATE) for r in r_h}
        need[h] = sorted(set().union(*[needed_texts(r["text"], pos_all, subs[h]) for r in sparse[names[h]]["rules"]]))
        missing = [r["text"] for r in sparse[names[h]]["rules"] for t in r["text"].split(" & ") if t not in pos_all]
        if missing:
            print(f"[Gen] {names[h]}: literals not in the vocabulary (rules skipped): {missing}")
        print(f"[Gen] {names[h]}: {len(subs[h])} candidate rules, {len(need[h])} literal columns")
    hd = torch.tensor(heads, device=device)
    idx = {h: torch.tensor([pos_all[t] for t in need[h]], dtype=torch.long, device=device) for h in heads}
    S, w = former.slot_size, int(cfg.get("clause_slots", 1))
    possible = step05.class_possible(training_data, vocab, device)
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    val_ids = list(training_data["val_videos"])
    rtpt = rtpt_utils.start(f"generalize-{args.exp}", len(val_ids) + len(test_ids))

    def collect(ids, desc):
        R = defaultdict(lambda: defaultdict(list))
        with torch.no_grad():
            for vi, vid in enumerate(tqdm(ids, desc=desc)):
                rtpt_utils.step(rtpt, desc)
                can = possible(vid)
                for frames in training_data["frames"][vid].split(128):
                    rows = step05._video_rows(former, training_data, vid, frames, device)
                    if len(rows["inputs"]) == 0:
                        continue
                    keep, y = step05_mine._head_rows(rows, can, head_mask, S, w)
                    keep, y = keep[:, hd], y[:, hd]
                    if not keep.any():
                        continue
                    lits = rule_lab.literal_rows(rule_net, rows["inputs"], derived)
                    t, n = rows["rows"].T
                    for j, h in enumerate(heads):
                        k = torch.nonzero(keep[:, j]).flatten()
                        if not len(k):
                            continue
                        r = R[h]
                        r["lits"].append(lits[k][:, idx[h]].cpu().numpy())
                        r["video"].append(np.full(len(k), vi)); r["n"].append(n[k].cpu().numpy())
                        r["y"].append(y[k, j].cpu().numpy())
                        r["onset"].append((t[k] + rows["first"][k, h]).cpu().numpy())
        out = {}
        for h in R:
            d = {k: np.concatenate(v) for k, v in R[h].items()}
            d["ev"], _ = sparse_rules.onset_ids(d["video"], d["n"], d["onset"], d["y"])
            out[h] = d
        return out

    val = collect(val_ids, "val")
    test = collect(test_ids, "test")

    def set_stats(C, rule_groups, conf=None):
        """Test precision / onset recall of a rule set (flag = any rule holds)."""
        y, ev = C.data["y"].astype(bool), C.data["ev"]
        flag = np.zeros(len(y), bool)
        for g in rule_groups:
            flag |= C.rule(g)
        n_on = max(len(np.unique(ev[ev >= 0])), 1)
        return {"rules": len(rule_groups), "flagged": int(flag.sum()),
                "precision": float(y[flag].mean()) if flag.any() else float("nan"),
                "recall": len(np.unique(ev[flag & (ev >= 0)])) / n_on}

    f3 = lambda x: "-" if x != x else f"{x:.3f}"
    md = [f"# Rule generalization (rules `{args.gen_rules}`, run {args.run_id})", "",
          f"Sparse rules: `{sparse_file}`. Per literal, the rule's other literals fixed, on val: siblings (left / "
          f"right, vehicle classes) merged when their precision >= the rule's - {args.gen_eps} with >= "
          f"{args.gen_min_onsets} onsets; the age profile over the bins {', '.join(duration.range_name(b, b) for b in range(NB))} "
          "frames (10 fps) segmented by BIC, the ranges = runs of such segments; synonym substitutes from the candidate rules (same scope, Jaccard >= "
          f"{args.gen_jaccard} of the rows); unneeded literals dropped first (v2); subsumed rules dropped. "
          "v3: every drop / merge / widening / subsumption kept only if the rule's Wilson lower bound over its onsets "
          "(onsets of onsets / precision) does not fall; the states same / base / below only describe. "
          "Then the sparse greedy cover again over the generalized rules. Test reports.", ""]
    summary, out = [], {}
    for h in heads:
        name = names[h]
        if h not in val or h not in test:
            continue
        pos = {t: k for k, t in enumerate(need[h])}
        Cv, Ct = Columns(val[h], pos), Columns(test[h], pos)
        rules = [r for r in sparse[name]["rules"] if all(t in pos for t in r["text"].split(" & "))]
        reps, gen = [], {}
        for r in rules:
            groups, rep = generalize_rule(r["text"], Cv, subs[h], args.gen_eps, args.gen_min_onsets,
                                          args.gen_jaccard)
            rep["test"] = stats(Ct.rule([[t] for t in r["text"].split(" & ")]), Ct.data["y"].astype(bool), Ct.data["ev"])
            rep["test_generalized"] = stats(Ct.rule(groups), Ct.data["y"].astype(bool), Ct.data["ev"])
            reps.append(rep)
            key = tuple(sorted(tuple(sorted(g)) for g in groups))
            gen.setdefault(key, {"groups": groups, "text": rep["generalized"], "from": []})["from"].append(len(reps))
        gl = list(gen.values())
        yv = Cv.data["y"].astype(bool)
        gl, subsumed = drop_subsumed(gl, Cv, args.gen_eps)
        rows_of = [np.nonzero(Cv.rule(g["groups"]))[0] for g in gl]
        chosen = sparse_rules.greedy_cover(rows_of, yv, Cv.data["ev"], args.sp_precision, args.sp_min_onsets,
                                           args.sp_max_rules, args.sp_max_overlap)
        orig_set = set_stats(Ct, [[[t] for t in r["text"].split(" & ")] for r in rules])
        dedup_set = set_stats(Ct, [g["groups"] for g in gl])
        sel_set = set_stats(Ct, [gl[c["rule"]]["groups"] for c in chosen])
        summary.append(f"| {name} | {orig_set['rules']} | {f3(orig_set['precision'])} / {f3(orig_set['recall'])} | "
                       f"{dedup_set['rules']} | {f3(dedup_set['precision'])} / {f3(dedup_set['recall'])} | "
                       f"{sel_set['rules']} | {f3(sel_set['precision'])} / {f3(sel_set['recall'])} |")
        print(f"[Gen] {name}: {orig_set['rules']} rules (test P {f3(orig_set['precision'])}, R {f3(orig_set['recall'])}) "
              f"-> {dedup_set['rules']} generalized -> {sel_set['rules']} selected (test P {f3(sel_set['precision'])}, "
              f"R {f3(sel_set['recall'])})")
        sec = ["", f"## {name}", "", "### Selected generalized rules (greedy cover on val)", "",
               "| # | rule | from sparse rules | val precision (onsets) | test precision (onsets) |", "|---|---|---|---|---|"]
        for i, c in enumerate(chosen):
            g = gl[c["rule"]]
            st = stats(Ct.rule(g["groups"]), Ct.data["y"].astype(bool), Ct.data["ev"])
            sec.append(f"| {i + 1} | {g['text']} | {', '.join(map(str, g['from']))} | {c['precision']:.2f} "
                       f"({c['onsets']}) | {f3(st['precision'])} ({st['onsets']}) |")
        sec += ["", "### Per sparse rule", ""]
        for i, rep in enumerate(reps):
            sec += [f"**{i + 1}. `{rep['rule']}`**: val {f3(rep['val']['precision'])} ({rep['val']['onsets']}), test "
                    f"{f3(rep['test']['precision'])} ({rep['test']['onsets']}) -> `{rep['generalized']}`: val "
                    f"{f3(rep['val_generalized']['precision'])} ({rep['val_generalized']['onsets']}), test "
                    f"{f3(rep['test_generalized']['precision'])} ({rep['test_generalized']['onsets']})", ""]
            for d in rep["dropped"]:
                sec.append(f"- `{d['literal']}` dropped: the rule without it {f3(d['without']['precision'])} "
                           f"({d['without']['onsets']} onsets)")
            for lr in rep["literals"]:
                c = lr["context"]
                sec.append(f"- `{lr['literal']}` (context without it: precision {f3(c['precision'])}, "
                           f"{c['onsets']} onsets)")
                if "family" in lr:
                    sec.append(f"  - siblings ({lr['family']['relation']}): " + "; ".join(
                        f"{s['literal']} {f3(s['precision'])} ({s['onsets']} onsets, {s['rows']} rows) {s['state']}"
                        f"{' MERGED' if s.get('merged') else ''}"
                        for s in lr["family"]["siblings"]))
                if "time" in lr:
                    tm = lr["time"]
                    sec.append("  - age bins: " + "; ".join(f"{b['bin']} {f3(b['precision'])} ({b['onsets']})"
                                                         for b in tm["bins"]))
                    sec.append("  - segments: " + "; ".join(
                        f"{duration.range_name(*u['bins'])} {f3(u['precision'])} ({u['onsets']}) "
                        f"{'in' if u['state'] == 'same' else u['state']}"
                        for u in tm["segments"]) + f" -> ranges: {', '.join(tm['ranges']) or 'none'}")
                if "substitutes" in lr:
                    sec.append("  - substitutes: " + "; ".join(
                        f"{s['literal']} {f3(s['precision'])} ({s['onsets']}, J {s['jaccard']:.2f}) {s['state']}"
                        f"{' MERGED' if s.get('merged') else ''}"
                        for s in lr["substitutes"]))
            sec.append("")
        if subsumed:
            sec += ["### Subsumed generalized rules (dropped before the greedy cover)", ""] + \
                   [f"- `{a}` by `{b}`" for a, b in subsumed] + [""]
        md_head = sec
        out[name] = {"original": orig_set, "generalized": dedup_set, "selected": sel_set,
                     "selected_rules": [{**gl[c["rule"]], **c} for c in chosen], "per_rule": reps,
                     "subsumed": subsumed}
        md += md_head
    md = md[:4] + ["| head | sparse rules | test P / R | generalized (dedup.) | test P / R | selected again | "
                   "test P / R |", "|---|---|---|---|---|---|---|"] + summary + md[4:]
    rep_dir = config.sync_dir(args, "generalize_v3")
    utils_data.save_json({"args": {k: getattr(args, k) for k in ("gen_rules", "gen_eps", "gen_min_onsets",
                                                                  "gen_jaccard")},
                          "sparse_file": sparse_file, "heads": out}, rep_dir / "generalize.json")
    (rep_dir / "generalize.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:6 + len(summary)]))
    print(f"[Gen] {rep_dir}/generalize.md / .json")


if __name__ == "__main__":
    main()
