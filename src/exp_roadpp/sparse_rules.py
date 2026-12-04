"""A few confident rules per head (2026-12-03, the user): the predicates are incomplete, so the rules cannot describe
everything; describe as precisely as the predicates allow with a small rule set, predict only what the rules are sure
of (precision first, recall later), and leave the rest as "not explained by the predicates" (candidates for new
predicates). Rules may be long; there must not be thousands of them; one prediction rests on at most 10 rules.

Candidates: the fitted rules of a rule-lab run (e.g. `*_wpworld`), positive weight only. A rule holds on a row when its
soft activation is >= 0.5. Per head, on the val videos (selection only):
  greedy cover, precision first: among the rules whose newly flagged rows reach precision >= --sp_precision (so
  the whole set keeps it) and add >= --sp_min_onsets new onsets, add the one with the highest Wilson lower bound of
  that precision; at most --sp_max_rules rules.
  Each rule's confidence = its val precision.
Prediction: the highest confidence of the selected rules that hold (none: silent, score 0); its explanation = the
holding selected rules, at most 10 shown, by confidence.
On the test videos:
  per head: rules, literals per rule, flagged rows (coverage), precision, onset recall; the holding rules per
  flagged row (mean / max); the full rule model (soft_logit over all rules) and the AtomFormer at the same number of
  flagged rows: their precision and onset recall (who is more precise when allowed as many alarms);
  the onsets no selected rule flags ("unexplained"), listed with video / agent / frame in the json;
  per rule: text, literals, val and test precision and onsets.

    ./run_roadpp_docker.sh --gpu 3 --sparse_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --sp_rules '*_wpworld'
Writes <output_dir>/sync/<time>_sparse_rules/sparse_rules.md / .json.
"""
import glob
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import (config, former_clips, rtpt_utils, rule_lab, rule_paper, step05, step05_mine, utils_data,
                            utils_pipe)
from src.exp_roadpp.baselines import atom_former

SHOW = 10           # rules listed per prediction at most


# ---------------------------------------------------------------- pure functions (numpy, unit-testable)
def rule_rows(hold_row, hold_rule, num_rules):
    """Row indices per rule from (row, rule) pairs."""
    o = np.argsort(hold_rule, kind="stable")
    cuts = np.searchsorted(hold_rule[o], np.arange(num_rules + 1))
    return [hold_row[o][cuts[r]:cuts[r + 1]] for r in range(num_rules)]


def wilson_lb(hits, n, z=1.96):
    """Lower bound of the Wilson interval of a precision (small supports count less)."""
    if n == 0:
        return 0.0
    p = hits / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def greedy_cover(rows_of, y, ev, precision, min_onsets, max_rules, max_overlap=1.0, allowed=None):
    """Selected rules (in order) with their stats. rows_of: row indices per rule; y: hit per row; ev: onset id per
    row (-1 for non-hit rows). Precision first: each step adds, among the rules whose newly flagged rows reach
    `precision` and add >= min_onsets new onsets, the one with the highest Wilson lower bound of that precision.
    A rule whose rows are more than `max_overlap` already flagged is a near copy of the chosen ones: skipped.
    allowed: a bool per rule (None: all)."""
    covered = np.zeros(len(y), bool)
    got = np.zeros(int(ev.max()) + 2 if len(ev) else 1, bool)      # onsets already flagged (index ev)
    yb = y.astype(bool)
    chosen, taken = [], set()
    for _ in range(max_rules):
        best = None
        for r, rows in enumerate(rows_of):
            if r in taken or not len(rows) or (allowed is not None and not allowed[r]):
                continue
            new = rows[~covered[rows]]
            if not len(new) or 1 - len(new) / len(rows) > max_overlap:
                continue
            hits = int(yb[new].sum())
            if hits < min_onsets or hits / len(new) < precision:      # fewer hit rows than onsets needed: skip
                continue
            e = ev[new]
            e = e[e >= 0]
            n_new = len(np.unique(e[~got[e]]))
            if n_new < min_onsets:
                continue
            key = (wilson_lb(hits, len(new)), n_new)
            if best is None or key > best[0]:
                best = (key, r, new)
        if best is None:
            break
        _key, r, new = best
        e = ev[new]
        e = np.unique(e[(e >= 0) & ~got[np.maximum(e, 0)]])
        rows = rows_of[r]
        covered[new] = True
        got[e] = True
        taken.add(r)
        er = ev[rows]
        chosen.append({"rule": r, "new_onsets": int(len(e)), "new_precision": float(yb[new].mean()),
                       "precision": float(yb[rows].mean()), "onsets": int(len(np.unique(er[er >= 0]))),
                       "rows": int(len(rows)), "cum_onsets": int(got.sum()),
                       "cum_precision": float(yb[covered].mean())})
    return chosen


# Literals that define a head's label rather than predict it (2026-12-03): the agent's own quantity the label is read
# from (in junction -> Jun, speed ~0 -> Stop, deceleration -> Brake / Stop, yaw -> turns). (head suffix, predicates)
DEFINITIONAL = ((("Jun",), ("in_junction", "after_junction")),
                (("Stop", "AV-Stop"), ("speed_lt_0p5", "speed_lt_2", "acc_lt_m2", "acc_lt_m0p5", "dspeed1s_lt_m1")),
                (("Brake", "AV-Brake"), ("acc_lt_m2", "acc_lt_m0p5", "dspeed1s_lt_m1")),
                (("TurLft", "AV-TurLft"), ("turning_left",)),
                (("TurRht", "AV-TurRht"), ("turning_right",)))


def definitional(head, literal):
    """Whether a literal text (e.g. 'wp:speed_lt_0p5(own)@1', 'bp:ego_speed_lt_2(own)@1') defines the head's
    label: a world or box predicate of the agent itself (scope own) the label is read from, negated or not."""
    if "(own)" not in literal or not any(f in literal for f in ("wp:", "wpe:", "bp:")):
        return False
    pred = literal.split(":", 1)[1].split("(", 1)[0]
    if "bp:" in literal:                                  # box predicates: "<row type>_<concept>"
        pred = pred.split("_", 1)[1] if "_" in pred else pred
    suffix = head.split(":", 1)[-1]
    return any(suffix in hs and pred in ps for hs, ps in DEFINITIONAL)


def sparse_score(hold_row, hold_rule, conf, n_rows):
    """(score per row = max confidence of the holding selected rules, 0 if none; holding count per row).
    conf: confidence per rule (nan = not selected)."""
    score, count = np.zeros(n_rows), np.zeros(n_rows, int)
    c = conf[hold_rule]
    k = ~np.isnan(c)
    np.maximum.at(score, hold_row[k], c[k])
    np.add.at(count, hold_row[k], 1)
    return score, count


def top_k_stats(s, y, ev, k):
    """Precision and onset recall of the k highest-scored rows."""
    if k <= 0:
        return float("nan"), 0.0
    o = np.argsort(-s, kind="stable")[:k]
    n_ev = max(len(np.unique(ev[ev >= 0])), 1)
    return float(y[o].mean()), len(np.unique(ev[o][ev[o] >= 0])) / n_ev


def onset_ids(video, n, onset, y):
    """Onset id per row (-1 for non-hit rows) and the (video, agent, onset) key per id."""
    ev = np.full(len(y), -1)
    hit = np.nonzero(y)[0]
    if not len(hit):
        return ev, np.zeros((0, 3), int)
    keys, inv = np.unique(np.stack([video[hit], n[hit], onset[hit]], 1), axis=0, return_inverse=True)
    ev[hit] = inv.reshape(-1)
    return ev, keys


# ---------------------------------------------------------------- main (server)
def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--sp_rules", type=str, default="*_wpworld", help="rule-lab result stem (rule_lab dir)")
    parser.add_argument("--sp_heads", type=str, default="", help="comma list; empty: every learned head with rules")
    parser.add_argument("--sp_precision", type=float, default=0.5, help="precision of the newly flagged rows")
    parser.add_argument("--sp_min_onsets", type=int, default=10, help="new val onsets a rule must add")
    parser.add_argument("--sp_max_overlap", type=float, default=0.8,
                        help="skip a rule whose val rows are more than this share already flagged (near copies)")
    parser.add_argument("--sp_definitional", type=str, default="exclude", choices=("exclude", "keep"),
                        help="rules with a literal that defines the head's label (`DEFINITIONAL`)")
    parser.add_argument("--sp_max_rules", type=int, default=20, help="rules per head at most")
    parser.add_argument("--sp_videos", type=int, default=0, help="val / test videos at most each (0: all)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.sp_rules}.rules.pt")))
    if not files:
        raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.sp_rules}.rules.pt")
    rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
    derived = rule_lab.Derived(rule_net, names)
    scorer = rule_paper.RuleScorer(files, rule_net, derived, 1, device)
    ext = rule_lab.ExtModel(rule_net, derived, True)
    head_mask = training_data["target_heads"].to(device)
    with_rules = set(scorer.head.unique().tolist())
    if args.sp_heads:
        heads = [names.index(h) for h in args.sp_heads.split(",") if h in names]
    else:
        heads = [h for h in torch.nonzero(head_mask).flatten().tolist() if h in with_rules]
    hr = former_clips.HeadRules(scorer, heads)
    hd = torch.tensor(heads, device=device)
    # candidates per head: the positive rules (columns of hr's activation)
    cols = {h: torch.nonzero((hr.head == h) & (hr.weight > rule_lab.DROP_WEIGHT)).flatten() for h in heads}
    S, w = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w * S))
    possible = step05.class_possible(training_data, vocab, device)
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    val_ids = list(training_data["val_videos"])
    if args.sp_videos:
        val_ids, test_ids = val_ids[:args.sp_videos], test_ids[:args.sp_videos]
    print(f"[Sparse] {len(files)} rule files, {len(heads)} heads, candidates "
          f"{sum(len(c) for c in cols.values())} positive rules; val {len(val_ids)}, test {len(test_ids)} videos")

    rtpt = rtpt_utils.start(f"sparse-{args.exp}", len(val_ids) + len(test_ids))

    def collect(ids, desc, scores):
        """Per head: video, agent, frame, hit, onset per row; (row, rule) holding pairs; former / full rules."""
        R = defaultdict(lambda: defaultdict(list))
        base = defaultdict(int)
        with torch.no_grad():
            for vi, vid in enumerate(tqdm(ids, desc=desc)):
                rtpt_utils.step(rtpt, desc.split("(")[-1].rstrip(")"))
                can = possible(vid)
                for frames in training_data["frames"][vid].split(128):
                    rows = step05._video_rows(former, training_data, vid, frames, device)
                    if len(rows["inputs"]) == 0:
                        continue
                    keep, y = step05_mine._head_rows(rows, can, head_mask, S, w)
                    keep, y = keep[:, hd], y[:, hd]
                    if not keep.any():
                        continue
                    _lits, act, z = hr(rows["inputs"])
                    pF = former.window_probs(former.forward_rows(rows))[:, k_win] if scores else None
                    t, n = rows["rows"].T
                    for j, h in enumerate(heads):
                        k = torch.nonzero(keep[:, j]).flatten()
                        if not len(k):
                            continue
                        r = R[h]
                        hold = act[k][:, cols[h]] >= 0.5
                        rr, cc = torch.nonzero(hold, as_tuple=True)
                        r["hold_row"].append(rr.cpu().numpy() + base[h]); r["hold_rule"].append(cc.cpu().numpy())
                        base[h] += len(k)
                        r["video"].append(np.full(len(k), vi)); r["n"].append(n[k].cpu().numpy())
                        r["t"].append(t[k].cpu().numpy()); r["y"].append(y[k, j].cpu().numpy())
                        r["onset"].append((t[k] + rows["first"][k, h]).cpu().numpy())
                        if scores:
                            r["former"].append(pF[k, h].float().cpu().numpy())
                            r["full"].append(torch.sigmoid(z[k, h]).float().cpu().numpy())
        return {h: {k: np.concatenate(v) for k, v in R[h].items()} for h in R}

    val = collect(val_ids, "Rows (val)", False)
    test = collect(test_ids, "Rows (test)", True)

    pad = int(torch.load(files[0], map_location="cpu")["num_literals"])   # the always-true padding literal
    text = lambda m: step05_mine.literal_text(ext, names, m)

    def rule_text(i):
        lits = [m for m, g in zip(hr.body[i].tolist(), hr.gate[i].tolist()) if m < pad and g >= rule_lab.DROP_GATE]
        return " & ".join(text(m) for m in lits), len(lits)

    out, md_rows, md_rules = {}, [], []
    for h in heads:
        if h not in val or h not in test or val[h]["y"].sum() == 0 or test[h]["y"].sum() == 0:
            continue
        nr = len(cols[h])
        v, te = val[h], test[h]
        v_ev, _ = onset_ids(v["video"], v["n"], v["onset"], v["y"])
        t_ev, t_keys = onset_ids(te["video"], te["n"], te["onset"], te["y"])
        texts = [rule_text(int(c)) for c in cols[h].tolist()]
        defin = np.array([any(definitional(names[h], lit) for lit in txt.split(" & ")) for txt, _n in texts], bool)
        allowed = ~defin if args.sp_definitional == "exclude" else None
        chosen = greedy_cover(rule_rows(v["hold_row"], v["hold_rule"], nr), v["y"].astype(bool), v_ev,
                              args.sp_precision, args.sp_min_onsets, args.sp_max_rules, args.sp_max_overlap, allowed)
        conf = np.full(nr, np.nan)
        for c in chosen:
            conf[c["rule"]] = c["precision"]
        n_rows = len(te["y"])
        s, cnt = sparse_score(te["hold_row"], te["hold_rule"], conf, n_rows)
        yt = te["y"].astype(bool)
        flag = s > 0
        k = int(flag.sum())
        n_onsets = int(len(t_keys))
        det = np.unique(t_ev[flag & (t_ev >= 0)])
        prec = float(yt[flag].mean()) if k else float("nan")
        rec = len(det) / max(n_onsets, 1)
        pf, rf = top_k_stats(te["former"], yt, t_ev, k)
        pu, ru = top_k_stats(te["full"], yt, t_ev, k)
        missed = np.setdiff1d(np.arange(n_onsets), det)
        t_rows = rule_rows(te["hold_row"], te["hold_rule"], nr)
        rules = []
        for c in chosen:
            txt, nlit = texts[c["rule"]]
            rows = t_rows[c["rule"]]
            rules.append({**c, "text": txt, "literals": nlit,
                          "test_precision": float(yt[rows].mean()) if len(rows) else float("nan"),
                          "test_onsets": int(len(np.unique(t_ev[rows][t_ev[rows] >= 0]))) if len(rows) else 0})
        # Per explained test onset: the selected rules (1-based, in selection order) that flag one of its rows
        # (2026-12-04: rule x cause matrix, `scripts/unexplained_causes.py`).
        by_onset = defaultdict(set)
        for i, c in enumerate(chosen):
            e = t_ev[t_rows[c["rule"]]]
            for o in np.unique(e[e >= 0]).tolist():
                by_onset[o].add(i + 1)
        explained = [{"video": test_ids[int(t_keys[o][0])], "agent": int(t_keys[o][1]), "onset": int(t_keys[o][2]),
                      "rules": sorted(r)} for o, r in sorted(by_onset.items())]
        name = names[h]
        out[name] = {"candidates": nr, "explained": explained, "definitional": int(defin.sum()), "rules": rules, "test_rows": n_rows, "test_onsets": n_onsets,
                     "flagged": k, "coverage": k / max(n_rows, 1), "precision": prec, "recall": rec,
                     "base_rate": float(yt.mean()),
                     "holding_mean": float(cnt[flag].mean()) if k else float("nan"),
                     "holding_max": int(cnt.max()) if n_rows else 0,
                     "former_same_k": {"precision": pf, "recall": rf}, "full_rules_same_k": {"precision": pu, "recall": ru},
                     "unexplained": [{"video": test_ids[int(a)], "agent": int(b), "onset": int(c)}
                                     for a, b, c in t_keys[missed]]}
        f3 = lambda x: "-" if x != x else f"{x:.3f}"
        md_rows.append(f"| {name} | {len(rules)}/{nr} | {int(defin.sum())} | {np.mean([r['literals'] for r in rules]) if rules else 0:.1f} | "
                       f"{f3(out[name]['base_rate'])} | {k} ({out[name]['coverage']:.1%}) | {f3(prec)} | {f3(rec)} | "
                       f"{f3(pu)} / {f3(ru)} | {f3(pf)} / {f3(rf)} | {f3(out[name]['holding_mean'])} / "
                       f"{out[name]['holding_max']} | {len(missed)}/{n_onsets} |")
        md_rules += ["", f"### {name}", "", "| # | rule | literals | val precision (onsets) | test precision (onsets) | "
                     "new onsets (val) | cumulative precision / onsets (val) |", "|---|---|---|---|---|---|---|"]
        md_rules += [f"| {i + 1} | {r['text']} | {r['literals']} | {r['precision']:.2f} ({r['onsets']}) | "
                     f"{f3(r['test_precision'])} ({r['test_onsets']}) | {r['new_onsets']} | "
                     f"{r['cum_precision']:.2f} / {r['cum_onsets']} |" for i, r in enumerate(rules)]
        print(f"[Sparse] {name}: {len(rules)} rules; test precision {f3(prec)}, recall {f3(rec)} ({k} rows); "
              f"same k: full rules {f3(pu)}, former {f3(pf)}")
    sel = [o for o in out.values()]
    mean = lambda key, sub=None: np.nanmean([(o[key] if sub is None else o[key][sub]) for o in sel]) if sel else float("nan")
    md = [f"# Sparse confident rules (rules `{args.sp_rules}`, run {args.run_id}; val selects, test reports)", "",
          f"Greedy cover on val: newly flagged rows precision >= {args.sp_precision}, >= {args.sp_min_onsets} new "
          f"onsets, <= {args.sp_max_rules} rules per head, near copies (> {args.sp_max_overlap:.0%} of the rows already "
          f"flagged) skipped; rules with a label-defining literal: {args.sp_definitional}. Score = the highest val precision of the holding selected "
          f"rules (silent if none). Explanation = the holding selected rules (<= {SHOW} shown). Full rules / former "
          "at the same k = the precision / onset recall of their k highest rows (k = the sparse rules' flagged rows).",
          "",
          f"Macro over {len(sel)} heads: rules {np.mean([len(o['rules']) for o in sel]) if sel else 0:.1f} "
          f"per head (total {sum(len(o['rules']) for o in sel)}), precision {mean('precision'):.3f}, onset recall "
          f"{mean('recall'):.3f}; same k: full rules {mean('full_rules_same_k', 'precision'):.3f} / "
          f"{mean('full_rules_same_k', 'recall'):.3f}, former {mean('former_same_k', 'precision'):.3f} / "
          f"{mean('former_same_k', 'recall'):.3f} (precision / recall)", "",
          "| head | rules / candidates | definitional candidates | literals per rule | base rate | flagged rows (coverage) | precision | onset "
          "recall | full rules same k (P / R) | former same k (P / R) | holding rules per flag (mean / max) | "
          "unexplained onsets |", "|---|" + "---|" * 11] + md_rows + ["", "## Rules"] + md_rules
    rep = config.sync_dir(args, f"sparse_rules_{args.sp_definitional}")
    utils_data.save_json({"args": {k: getattr(args, k) for k in ("sp_rules", "sp_precision", "sp_min_onsets",
                                                                  "sp_max_rules", "sp_max_overlap", "sp_definitional")}, "heads": out},
                         rep / "sparse_rules.json")
    (rep / "sparse_rules.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:8 + len(md_rows)]))
    print(f"[Sparse] {rep}/sparse_rules.md / .json")


if __name__ == "__main__":
    main()
