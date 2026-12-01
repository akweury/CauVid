"""Two-level rule search with predicate invention for one head (2026-11-30, the user: find rules like the hand rules
of Car:Jun without writing them by hand).

The hand rules have the shape  head <- c1 & c2 & ... & (t1 | t2 | ...): an intersection of necessary conditions and one
block that is a union of terms ("has the right of way": no traffic light | own road & own road green | ...). A plain
DNF search has to repeat the conditions in every term and needs every term to be strong on its own; this searches
the two levels directly:

  1. outer (necessary conditions): from the scope's rows, add one literal at a time, the one with the highest train
     precision among those that keep the onset recall >= --js_keep x the current one on train and val and raise the
     precision by >= --js_gain on train and above the current one on val; stop when none does (or the recall would
     fall below --js_min_recall x the scope's).
  2. inner (the block): on the rows of the conditions, terms = single literals and pairs of literals (a pair only if
     its precision beats both of its literals'); a term qualifies if its rows' precision beats the conditions' by
     --js_gain on train and the conditions' on val, with >= --js_min_onsets train onsets. Greedy cover, scored by what
     a term adds (its new predictions, not yet the block's): the new predictions' precision >= --js_term_p ('rule':
     the block's current precision) on train and val; add the one with the largest (new train onsets caught) x (the
     new predictions' train precision), until the block catches
     >= --js_cover of the conditions' onsets or no term adds >= --js_min_onsets. The block is kept if the rule's
     precision rises by >= --js_gain on train and on val.
  3. predicate invention: the block becomes a new literal "invented_1" (its terms listed), the rule
     "c1 & ... & invented_1"; then the outer step once more on it (refine).

Literals: --js_lits pred (no simulator truth: arm_former heads, the video's traffic lights, the junction in view, the
box literals) or gt (the simulator's) or both; each also negated; literals true on the same train and val rows are
merged. Rows and numbers exactly as `hand_rules` (`hand_rules.prepare`, --hr_eventual True): a prediction is the rows
of one agent toward its next onset, right iff it does the head later in the video; recall = onsets with a rule row
>= --hr_lead frames before; unverifiable rows out. The search counts on train (val as the check); the final rule,
its terms and --js_ref (a hand rule set, for comparison) are evaluated by `hand_rules`' own stats.

    ./run_roadpp_docker.sh --gpu 3 --jun_search -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --hr_head Car:Jun --hr_train_videos 200 --hr_val_videos 200 --hr_eventual True \\
        --js_lits pred --hr_scope predicted_junction_in_view --js_ref @car_jun_near_nohead_noahead_pred_jv_nostop
Writes <output_dir>/sync/<date-time>_jun_search_<head>_<lits>/jun_search.md / .json.
"""
import bisect

import torch

from src.exp_roadpp import arm_former, config, hand_rules as hr, step05, utils_data, utils_pipe

_ARMS = arm_former.CLASSES
# no simulator truth (the boxes and label atoms are the input, as the user set on 2026-11-30)
PRED_CANDS = (["inc:lane", "stop:approach", "slow:approach", "between:car", "near:yes", "vjtl:none", "jun:pred", "jun:lab", "jun:lab2s",
               "tl:any"]
              + [f"vtl:{c}" for c in hr.TL_COLORS]
              + [f"vtl_arm_{a}:{c}" for a in hr.TL_ARMS for c in hr.TL_COLORS]
              + [f"arm:{k}" for k in _ARMS]
              + [x for x in hr.BOX_LITS if not x.startswith("!")])
# (2026-12-01, the user) the general arm_former heads (`hand_rules.AF_HEADS`): a two-class head as its "yes", a
# multi-class head every class; af_ predicted, afgt_ the simulator's
_AF = [f"{h}:{c}" for h in hr.AF_HEADS for c in arm_former.HEADS[h]
       if not (arm_former.HEADS[h] == ("no", "yes") and c == "no")]
PRED_CANDS += [f"af_{x}" for x in _AF]
# (2026-12-01) the geometric predicates (`geo3d`, no model): a two-class one as its "yes", geo_dist every class
PRED_CANDS += [f"{k}:{c}" for k, cs in hr.geo3d.LITS.items() for c in cs if not (cs == ("no", "yes") and c == "no")]
# the simulator's (the upper bound); no future literal (leavegt)
GT_CANDS = (["incgt:lane", "stopgt:approach", "slowgt:approach", "aheadgt:car", "leadgt:waiting", "firstgt:road",
             "jtlgt:none", "egomovgt:yes", "oppmovgt:yes", "distgt:<10m", f"distgt:<{hr.NEAR_M}m", "distgt:<50m"]
            + [f"egotlgt:{c}" for c in ("green", "amber", "red", "none")]
            + [f"tl_arm_{a}:{c}" for a in hr.TL_ARMS for c in hr.TL_COLORS]
            + [f"armgt:{k}" for k in _ARMS] + [f"afgt_{x}" for x in _AF])
# (2026-12-01, the user: an old literal the new heads cover is left out, only the new one used) between:car /
# aheadgt:car -> ahead; leadgt:waiting -> lead20; firstgt:road -> first; near:yes / distgt:<Xm -> dist
OVERLAPPED = {"between:car", "near:yes", "aheadgt:car", "leadgt:waiting", "firstgt:road", "distgt:<10m",
              f"distgt:<{hr.NEAR_M}m", "distgt:<50m"}
PRED_CANDS = [x for x in PRED_CANDS if x not in OVERLAPPED]
GT_CANDS = [x for x in GT_CANDS if x not in OVERLAPPED]


# (2026-12-01, the user: rules on roadpp without any model, SUMO-trained or other) the labels of the agent, the
# junction in view by the other agents' labels, the video's traffic lights, the box and the ground-plane geometry
LABEL_CANDS = ([f"lab:{x}" for x in hr.LAB_NAMES] + ["jun:lab", "jun:lab2s", "vjtl:none", "tl:any"]
               + [f"vtl:{c}" for c in hr.TL_COLORS]
               + [f"vtl_arm_{a}:{c}" for a in hr.TL_ARMS for c in hr.TL_COLORS]
               + [x for x in hr.BOX_LITS if not x.startswith("!")]
               + [f"{k}:{c}" for k, cs in hr.geo3d.LITS.items() for c in cs if not (cs == ("no", "yes") and c == "no")]
               + [f"dir:{d}" for d in hr.DIR_CLASSES])          # the direction model (`dir_model`), if trained


def candidates(kind):
    base = {"pred": PRED_CANDS, "gt": GT_CANDS, "both": PRED_CANDS + GT_CANDS, "labels": LABEL_CANDS}[kind]
    # tl:any / tl:none have no "!" form (each is the other's negation)
    return [p + x for x in base for p in ("", "!") if not (p and x.startswith("tl:"))] + \
        (["tl:none"] if "tl:any" in base else [])


def neg(x):
    return x[1:] if x.startswith("!") else "!" + x


class Rows:
    """The counted rows of one split (`known`) and what a prediction / a caught onset is, for many masks at once."""

    def __init__(self, t, known, onsets, lead, F):
        self.idx = torch.nonzero(known).flatten()
        dev = F.device
        self.F = F[self.idx]                                                 # (K, L) bool
        meta = t["meta"][self.idx.to(t["meta"].device)].cpu().tolist()
        by_agent = {}
        for v, n, tt, f in t["meta"][t["y"].to(t["meta"].device)].cpu().tolist():
            by_agent.setdefault((v, n), set()).add(tt + f)
        by_agent = {k: sorted(x) for k, x in by_agent.items()}
        units, unit_idx, right = {}, [], []
        on_ids, oid = {}, []
        for v, n, tt, _f in meta:
            ons = by_agent.get((v, n), [])
            j = bisect.bisect_left(ons, tt)                                  # `hand_rules.predictions`
            key = (v, n, ons[j] if j < len(ons) else None)
            if key not in units:
                units[key] = len(units)
                right.append(key[2] is not None)
            unit_idx.append(units[key])
            j2 = bisect.bisect_right(ons, tt)                                # `hand_rules.eventual_onsets`
            o = (v, n, ons[j2]) if j2 < len(ons) else None
            if o is not None and o in onsets and tt <= o[2] - lead:
                on_ids.setdefault(o, len(on_ids))
                oid.append(on_ids[o])
            else:
                oid.append(-1)
        self.unit_idx = torch.tensor(unit_idx, dtype=torch.long, device=dev)
        self.right = torch.tensor(right, dtype=torch.bool, device=dev)
        oid = torch.tensor(oid, dtype=torch.long, device=dev)
        self.osel = torch.nonzero(oid >= 0).flatten()
        self.oid = oid[self.osel]
        self.n_onsets = len(onsets)
        self.n_units, self.n_on = len(units), len(on_ids)

    def score(self, M, block=512):
        """(predictions, right ones, onsets caught) per column of M (K, C) bool."""
        out = [], [], []
        for i in range(0, M.shape[1], block):
            m = M[:, i:i + block].float()
            u = torch.zeros((self.n_units, m.shape[1]), device=m.device).index_add_(0, self.unit_idx, m) > 0
            o = torch.zeros((self.n_on, m.shape[1]), device=m.device).index_add_(0, self.oid, m[self.osel]) > 0
            out[0].append(u.sum(0))
            out[1].append(u[self.right].sum(0))
            out[2].append(o.sum(0))
        return [torch.cat(x).cpu() for x in out]

    def metrics(self, M):
        """{"P", "R", "pred", "right", "onsets"} tensors per column of M."""
        p, r, c = self.score(M)
        return {"P": r / p.clamp(min=1), "R": c / max(self.n_onsets, 1), "pred": p, "right": r, "onsets": c}


def _one(m):
    return {k: float(v[0]) for k, v in m.items()}


def outer(rows, lits, start, used, args, floor, trace):
    """Necessary conditions added to the masks start ({sp: (K,) bool}); used: literals already in the rule."""
    cur = {sp: _one(r.metrics(start[sp][:, None])) for sp, r in rows.items()}
    while True:
        cand = [i for i, x in enumerate(lits) if x not in used and neg(x) not in used]
        if not cand:
            break
        met = {sp: r.metrics(start[sp][:, None] & r.F[:, cand]) for sp, r in rows.items()}
        tr, va = met["train"], met["val"]
        ok = ((tr["R"] >= args.js_keep * cur["train"]["R"]) & (va["R"] >= args.js_keep * cur["val"]["R"])
              & (tr["R"] >= floor["train"]) & (tr["P"] >= cur["train"]["P"] + args.js_gain)
              & (va["P"] > cur["val"]["P"]) & (tr["onsets"] >= args.js_min_onsets))
        order = torch.argsort(tr["P"] - (~ok).float() * 10, descending=True)
        alts = [f"{hr.to_readable(lits[cand[j]])} (train P {tr['P'][j]:.3f} R {tr['R'][j]:.3f})"
                for j in order[:4].tolist() if ok[j]]
        if not ok.any():
            break
        j = int(order[0])
        x = lits[cand[j]]
        used.append(x)
        for sp, r in rows.items():
            start[sp] = start[sp] & r.F[:, cand[j]]
        cur = {sp: {k: float(v[j]) for k, v in met[sp].items()} for sp in rows}
        trace.append({"literal": hr.to_readable(x), "train": cur["train"], "val": cur["val"], "alternatives": alts[1:]})
        print(f"[jun_search] + {hr.to_readable(x)}: train P {cur['train']['P']:.3f} R {cur['train']['R']:.3f} | "
              f"val P {cur['val']['P']:.3f} R {cur['val']['R']:.3f}")
    return start, cur


def inner(rows, lits, core, used, args, trace):
    """The block: a union of terms (one literal or a pair) on the rows of the conditions core."""
    base = {sp: _one(r.metrics(core[sp][:, None])) for sp, r in rows.items()}
    free = [i for i, x in enumerate(lits) if x not in used and neg(x) not in used]
    single = {sp: r.metrics(core[sp][:, None] & r.F[:, free]) for sp, r in rows.items()}
    p1 = {i: float(single["train"]["P"][k]) for k, i in enumerate(free)}
    terms = []                                                    # (columns, train P, val P)
    good = lambda tr_p, va_p, ons: (tr_p >= base["train"]["P"] + args.js_gain) & (va_p > base["val"]["P"]) & \
        (ons >= args.js_min_onsets)
    g1 = good(single["train"]["P"], single["val"]["P"], single["train"]["onsets"])
    terms += [((i,), float(single["train"]["P"][k])) for k, i in enumerate(free) if g1[k]]
    if args.js_pairs == "True":
        pairs = [(a, b) for k, a in enumerate(free) for b in free[k + 1:] if lits[a].lstrip("!") != lits[b].lstrip("!")]
        for s in range(0, len(pairs), 1024):
            chunk = pairs[s:s + 1024]
            pa = torch.tensor([a for a, _ in chunk], device=rows["train"].F.device)
            pb = torch.tensor([b for _, b in chunk], device=rows["train"].F.device)
            met = {sp: r.metrics(core[sp][:, None] & r.F[:, pa] & r.F[:, pb]) for sp, r in rows.items()}
            g = good(met["train"]["P"], met["val"]["P"], met["train"]["onsets"])
            for k, (a, b) in enumerate(chunk):
                pt = float(met["train"]["P"][k])
                if g[k] and pt >= max(p1[a], p1[b]) + args.js_gain:
                    terms.append(((a, b), pt))
    print(f"[jun_search] block: {len(terms)} qualifying terms on the conditions' rows (train P {base['train']['P']:.3f})")
    term_mask = lambda r, cols: r.F[:, list(cols)].all(dim=1)
    cov = {sp: torch.zeros_like(core[sp]) for sp in rows}
    cur = {sp: {"P": 0.0, "R": 0.0, "onsets": 0.0, "pred": 0.0, "right": 0.0} for sp in rows}
    chosen = []
    while terms and len(chosen) < args.js_max_terms and cur["train"]["onsets"] < args.js_cover * base["train"]["onsets"]:
        M = {sp: torch.stack([core[sp] & (cov[sp] | term_mask(r, c)) for c, _ in terms], 1) for sp, r in rows.items()}
        met = {sp: rows[sp].metrics(M[sp]) for sp in rows}
        # (2026-12-01, the user) scored by what the term adds: its new predictions (not covered by the block yet)
        # and their precision, not the term's own precision (its rows overlap the block's)
        d_pred = {sp: met[sp]["pred"].float() - cur[sp]["pred"] for sp in rows}
        d_right = {sp: met[sp]["right"].float() - cur[sp]["right"] for sp in rows}
        mp = {sp: torch.where(d_pred[sp] > 0, d_right[sp] / d_pred[sp].clamp(min=1), torch.ones_like(d_pred[sp]))
              for sp in rows}
        thr = {sp: max(cur[sp]["P"] if args.js_term_p == "rule" else float(args.js_term_p),
                       base[sp]["P"] + (args.js_gain if sp == "train" else 0.0)) for sp in rows}
        new = met["train"]["onsets"] - cur["train"]["onsets"]
        ok = (new >= args.js_min_onsets) & (d_pred["train"] > 0) & (mp["train"] >= thr["train"]) & \
            (mp["val"] >= thr["val"])
        score = torch.where(ok, new * mp["train"], torch.full_like(new, -1.0))
        j = int(torch.argmax(score))
        if score[j] <= 0:
            break
        cols, pt = terms.pop(j)
        for sp, r in rows.items():
            cov[sp] = cov[sp] | term_mask(r, cols)
        name = " & ".join(hr.to_readable(lits[c]) for c in cols)
        step = {"term": name, "term_train_P": pt, "new_train_onsets": float(new[j]),
                **{f"new_{sp}_pred": float(d_pred[sp][j]) for sp in rows},
                **{f"new_{sp}_P": float(mp[sp][j]) for sp in rows}}
        cur = {sp: {k: float(v[j]) for k, v in met[sp].items()} for sp in rows}
        chosen.append(cols)
        trace.append({**step, "train": cur["train"], "val": cur["val"]})
        print(f"[jun_search] block + ({name}): new onsets {int(new[j])}, new predictions train "
              f"{int(step['new_train_pred'])} (P {step['new_train_P']:.3f}) val {int(step['new_val_pred'])} "
              f"(P {step['new_val_P']:.3f}) -> train P {cur['train']['P']:.3f} R {cur['train']['R']:.3f} | "
              f"val P {cur['val']['P']:.3f} R {cur['val']['R']:.3f}")
    keep = bool(chosen) and all(cur[sp]["P"] >= base[sp]["P"] + args.js_gain for sp in rows)
    return (chosen if keep else []), cov, base, cur


def main():
    parser = hr.add_args(utils_pipe.get_parser())
    parser.add_argument("--js_lits", type=str, default="pred", choices=("pred", "gt", "both", "labels"))
    parser.add_argument("--js_ref", type=str, default="", help="a hand rule set to compare (e.g. @<name>)")
    parser.add_argument("--js_keep", type=float, default=0.95, help="outer: keep this share of the recall per literal")
    parser.add_argument("--js_min_recall", type=float, default=0.85, help="outer: never below this x the scope's recall")
    parser.add_argument("--js_gain", type=float, default=0.01, help="minimum precision gain (train)")
    parser.add_argument("--js_min_onsets", type=int, default=2, help="train onsets of a literal / of a term's gain")
    parser.add_argument("--js_cover", type=float, default=0.95, help="inner: stop at this share of the conditions' onsets")
    parser.add_argument("--js_max_terms", type=int, default=8)
    parser.add_argument("--js_term_p", type=str, default="rule",
                        help="inner: a term's new predictions need this precision on train and val ('rule': the "
                             "block's current precision, so it never falls; or a number); always > the conditions'")
    parser.add_argument("--js_pairs", type=str, default="True", help="inner: terms of two literals too")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    if args.hr_eventual != "True" or args.hr_sim == "True":
        raise ValueError("jun_search counts as hand_rules --hr_eventual True --hr_sim False")
    cfg = step05.get_cfg(config.get_step_05_input(args))
    lits = candidates(args.js_lits)
    ref = hr.resolve(args.js_ref, "rules") if args.js_ref else ""
    n_ref = len([r for r in ref.split(";") if r.strip()])
    args.hr_rules = "; ".join(lits + ([ref] if ref else []))
    args.hr_scope = hr.resolve(args.hr_scope, "scope")
    args.hr_vis = 0
    out_dir = config.sync_dir(args, f"jun_search_{args.hr_head.replace(':', '_')}_{args.js_lits}")
    c = hr.prepare(args, cfg)
    dev = cfg["device"]

    # literal columns; literals true on the same train and val rows merged (the first name kept)
    cols = torch.tensor([c.col[x] for x in lits], device=dev)
    rows, same = {}, {}
    keyed, keep_lits = {}, []
    sigs = [torch.cat([c.data[sp]["F"][c.known[sp]][:, cols[i]] for sp in ("train", "val")]) for i in range(len(lits))]
    for i, x in enumerate(lits):
        if not sigs[i].any():
            continue
        k = hash(sigs[i].cpu().numpy().tobytes())
        if k in keyed and torch.equal(sigs[keyed[k]], sigs[i]):
            same.setdefault(lits[keyed[k]], []).append(x)
            continue
        keyed[k] = i
        keep_lits.append(x)
    lits = keep_lits
    cols = torch.tensor([c.col[x] for x in lits], device=dev)
    for sp, t in c.data.items():
        rows[sp] = Rows(t, c.known[sp], c.scope_onsets[sp], args.hr_lead, t["F"][:, cols].bool())
    print(f"[jun_search] {len(lits)} literals ({sum(len(v) for v in same.values())} merged as equal); rows "
          + ", ".join(f"{sp} {len(r.idx)} ({r.n_onsets} onsets)" for sp, r in rows.items()))

    start = {sp: torch.ones(len(r.idx), dtype=torch.bool, device=dev) for sp, r in rows.items()}
    scope0 = {sp: _one(r.metrics(start[sp][:, None])) for sp, r in rows.items()}
    floor = {sp: args.js_min_recall * scope0[sp]["R"] for sp in rows}
    used, tr_outer, tr_inner, tr_refine = [], [], [], []
    core, _ = outer(rows, lits, start, used, args, floor, tr_outer)
    conds = list(used)
    terms, cov, _, _ = inner(rows, lits, core, used, args, tr_inner)
    if terms:
        rule = {sp: core[sp] & cov[sp] for sp in rows}
        outer(rows, lits, rule, used, args, floor, tr_refine)
    extra = used[len(conds):]

    # the result in hand_rules syntax: the invented literal expanded (one rule per term), evaluated exactly
    term_txt = [" & ".join(lits[i] for i in cols_) for cols_ in terms]
    body = " & ".join(conds + extra)
    dnf = [f"t{k + 1}:= {body} & {tt}" for k, tt in enumerate(term_txt)] if terms else [f"conds:= {body}"]
    parsed, _ = hr.parse_rules("; ".join(dnf), {x: None for x in c.col})
    def exact(ms):
        """hand_rules' numbers of the union of the parsed rules ms (None: every counted row)."""
        res = {}
        for sp, t in c.data.items():
            m = torch.zeros(len(t["F"]), dtype=torch.bool, device=dev) if ms is not None else c.known[sp].clone()
            for r in ms or []:
                m |= hr.rule_holds(t, r, c.col)
            res[sp] = hr._plain(c.stats(sp, t, m & c.known[sp]))
        return res
    results = [{"rule": "found rule (union of the terms)", **exact(parsed)}]
    results += [{"rule": hr.to_readable(d), **exact([r])} for d, r in zip(dnf, parsed)] if len(parsed) > 1 else []
    results.append({"rule": "conditions only: " + (hr.to_readable(" & ".join(conds)) or "-"),
                    **exact(hr.parse_rules(" & ".join(conds), {x: None for x in c.col})[0] if conds else None)})
    results.append({"rule": "every counted row (scope)", **exact(None)})
    if n_ref:
        results.append({"rule": f"reference {args.js_ref}", **exact(c.rules[-n_ref:])})

    inv = " | ".join("(" + " & ".join(hr.to_readable(lits[i]) for i in cc) + ")" for cc in terms)
    found = (" & ".join(hr.to_readable(x) for x in conds) + (" & invented_1" if terms else "")
             + "".join(f" & {hr.to_readable(x)}" for x in extra))
    md = [f"# Two-level rule search of {args.hr_head} ({args.js_lits} literals)", "",
          f"{len(lits)} literals; scope {hr.to_readable(args.hr_scope) or 'all rows'}; train {len(c.tr_ids)} videos "
          f"({rows['train'].n_onsets} onsets), val {len(c.va_ids)} videos ({rows['val'].n_onsets} onsets). "
          f"P per prediction, R = onset recall, as hand_rules --hr_eventual True.", "",
          "## Found rule", "", "```", f"{args.hr_head} <- {found}",
          *([f"invented_1 := {inv}"] if terms else []), "```", "",
          "| rule | train P | train R | val P (right / all) | val R (onsets) |", "|---|---|---|---|---|"]
    for x in results:
        tr, va = x["train"], x["val"]
        md.append(f"| {x['rule']} | {tr['precision']:.3f} | {tr['onset_recall']:.3f} | {va['precision']:.3f} "
                  f"({va.get('right_predictions', 0)} / {va.get('predictions', 0)}) | {va['onset_recall']:.3f} "
                  f"({va['onsets']}) |")
    md += ["", "## Steps", "", "Outer (necessary conditions), on the scope's rows "
           f"(train P {scope0['train']['P']:.3f} R {scope0['train']['R']:.3f}):", "",
           "| + literal | train P | train R | val P | val R | next best |", "|---|---|---|---|---|---|"]
    for s in tr_outer + [dict(x, literal="(refine) " + x["literal"]) for x in tr_refine]:
        md.append(f"| {s['literal']} | {s['train']['P']:.3f} | {s['train']['R']:.3f} | {s['val']['P']:.3f} | "
                  f"{s['val']['R']:.3f} | {'; '.join(s['alternatives'][:2])} |")
    md += ["", "Inner (the block, greedy cover; cumulative):", "",
           "| + term | new train onsets | term train P | new pred train (P) | new pred val (P) | train P | train R | "
           "val P | val R |", "|---|---|---|---|---|---|---|---|---|"]
    for s in tr_inner:
        md.append(f"| {s['term']} | {s['new_train_onsets']:.0f} | {s['term_train_P']:.3f} | "
                  f"{s['new_train_pred']:.0f} ({s['new_train_P']:.3f}) | {s['new_val_pred']:.0f} ({s['new_val_P']:.3f}) | "
                  f"{s['train']['P']:.3f} | "
                  f"{s['train']['R']:.3f} | {s['val']['P']:.3f} | {s['val']['R']:.3f} |")
    if not terms:
        md += ["", "No block kept (no term qualified, or the block did not raise the precision on train and val)."]
    md += ["", "Check it with hand_rules (same numbers, plus keyframes):", "", "```",
           f"--hr_rules '{'; '.join(dnf)}' --hr_scope '{args.hr_scope}'", "```"]
    if same:
        md += ["", "Merged literals (true on the same rows): " +
               "; ".join(f"{hr.to_readable(k)} = {', '.join(hr.to_readable(v) for v in vs)}" for k, vs in same.items())]
    (out_dir / "jun_search.md").write_text("\n".join(md) + "\n")
    utils_data.save_json(hr._plain({"head": args.hr_head, "lits": args.js_lits, "conditions": conds, "refine": extra,
                                    "invented_1": [[lits[i] for i in cc] for cc in terms], "dnf": dnf,
                                    "results": results, "outer": tr_outer, "inner": tr_inner, "refine_steps": tr_refine,
                                    "args": {k: v for k, v in vars(args).items() if k.startswith("js_")}}),
                         out_dir / "jun_search.json")
    print("\n".join(md))
    print(f"[jun_search] run folder (download it): {out_dir}")


if __name__ == "__main__":
    main()
