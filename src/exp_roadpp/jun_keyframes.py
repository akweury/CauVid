"""Keyframes of a head: its onsets, or the failures of a hand rule; one file per frame (2026-11-28).

--kf_mode onsets    --kf_num random onsets of --kf_head; frames at --kf_times s from the onset.
--kf_mode failures  --kf_num random failures of --kf_rule (`hand_rules` syntax), the timing ignored (2026-11-28, the
                    user: does the predicted event happen at all?): rows where the rule holds and the agent never
                    does the head afterwards (`pair_table.fp_classes` "never" and "after": it did it only before),
                    one per agent; a row whose agent does it later at any time counts as right. Frames at
                    --kf_fail_times s from the predicting frame; the title gives the agent's next actions (its own
                    class's labels switching on within the horizon). The camera view (right) shows only
                    the agent's box and the traffic lights; the top view (left) as always.
--kf_mode missed    --kf_num random onsets of the head the rule misses (it holds on none of the onset's hit rows);
                    frames at --kf_times s from the onset; the title gives the rule's conditions that fail at the
                    onset's last hit row (or the exception that blocks it). Camera view as in failures.
--kf_mode errors    both (the rule computed once): <run>/fail/ and <run>/missed/, --kf_num cases each.
Cases from the first --kf_val_videos val videos; the agent outlined in red. The text says only what matters; the
video, agent and frame are in the folder name. `hand_rules` renders the errors of its rules itself (`error_cases`,
`render_cases`; 2026-11-28, the user: one command).

    ./run_roadpp_docker.sh --gpu 3 --jun_keyframes -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --kf_head Car:Jun --kf_mode failures
Writes <output_dir>/sync/<date-time>_keyframes_<head>[_<mode>_<rule hash>]/<case>/<k>_<time>s.png (+ cases.json with the rule in
failures mode).
"""
import hashlib
import random
from pathlib import Path

import torch

from src.exp_roadpp import config, hand_rules, residual_clips, step05, step05_mine, utils_data, utils_pipe
from src.exp_roadpp.pair_table import collect, fp_classes, split_tables
from src.exp_roadpp.rule_direct import head_rows

USER_RULE = "!shp:rec_w_shrink+h_shrink(own)@1 & av:tl_grow(other)@1"
ON_TIMES = (-4, -3, -2, -1, 0, 1, 2)          # s from the onset (onsets, missed)
FAIL_TIMES = (-1, 0, 1, 2, 4)                 # s from the predicting frame (failures)


def when_text(s, zero):
    return zero if s == 0 else f"{s:+.0f} s" if s == int(s) else f"{s:+.1f} s"


def error_cases(t, m, in_scope, rules, rule_labels, col, leave, nxt, sel_names, vids, num, H, S, eventual, head, rng,
                missed=True, fail=True, seen_s=None, lead=10, visible=None):
    """(cases [(video index, agent, reference frame, case name, why, kind)], why_at) of the rules' union m (rows,
    already within the scope in_scope) on the table t: missed onsets (kind "missed"; why_at(row) gives the failing
    conditions per rule) and failures (kind early / later / after / never). eventual: no timing (`hand_rules
    --hr_eventual`): missed = onsets with no rule row of the agent before them; a failure = no head later in the video
    (also when the agent leaves the view or the video ends first)."""
    device = m.device
    cases, why_at = [], None
    meta = t["meta"].cpu().tolist()
    if missed:
        last = {}                                                        # onset -> its last hit row (time order)
        for i in torch.nonzero(t["y"]).flatten().tolist():
            v, n, tt, f = meta[i]
            last[(v, n, tt + f)] = i
        all_on = set(last)
        if eventual:
            y_ev = hand_rules.eventual_targets(t, H, S)
            known = torch.ones_like(y_ev)                # (2026-11-29) every prediction counts
            # onsets without the agent in view right before them: not counted (as hand_rules)
            unseen = hand_rules.unseen_onsets(t, visible if visible is not None else in_scope, all_on, lead)
            known = known & ~hand_rules.rows_toward(t, y_ev, unseen)
            all_on = all_on - unseen
            in_on = hand_rules.eventual_onsets(t, known & in_scope, all_on, lead)
            caught = hand_rules.eventual_onsets(t, m & known, in_on, lead)
        else:
            in_on = hand_rules.onset_set(t, in_scope)
            caught = hand_rules.onset_set(t, m) & in_on
        miss = sorted(in_on - caught)
        print(f"[Keyframes] {len(in_on)} onsets of {head} in scope{' (eventual)' if eventual else ''}; the rules "
              f"catch {len(caught)} ({len(caught) / max(len(in_on), 1):.3f}), miss {len(miss)}")
        per_rule = []
        for r, lab in zip(rules, rule_labels):
            conds = [(hand_rules.to_readable(" | ".join(c)), t["F"][:, [col[x] for x in c]].any(dim=1)) for c in r[0]]
            blocks = [(hand_rules.to_readable(" & ".join(" | ".join(c) for c in e)), hand_rules._conj_holds(t, e, col))
                      for e in r[1]]
            per_rule.append((lab, conds, blocks))
        row_of = {(v, n, tt): i for i, (v, n, tt, _f) in enumerate(meta)}

        def why_at(v, n, f):
            """Per rule one line [(text, colour)] at agent n's row of frame f: every condition, the unsatisfied ones
            red, the others black; an exception ("unless") red where it blocks the rule (2026-11-30, the user).
            No row: not evaluated there."""
            i = row_of.get((v, n, f))
            if i is None:
                return [[("rule not evaluated here (not at risk)", "black")]]
            lines = []
            for lab, conds, blocks in per_rule:
                parts = [(f"{lab}:", "black")] if lab and len(per_rule) > 1 else []
                for j, (txt, cm) in enumerate(conds):
                    if j:
                        parts.append(("&", "black"))
                    parts.append((f"({txt})" if "|" in txt else txt, "black" if bool(cm[i]) else "red"))
                for txt, bm in blocks:
                    parts += [("unless", "black"), (txt, "red" if bool(bm[i]) else "black")]
                lines.append(parts)
            return lines

        for v, n, f_on in rng.sample(miss, min(num, len(miss))):
            cases.append((v, n, f_on, f"missed_{vids[v]}_a{n}_f{f_on}", "", "missed"))
    if fail:
        fp = fp_classes(t, m, H, S, masks=True)
        kind = torch.full((len(m),), -1, dtype=torch.long, device=device)
        kinds = ("early", "later", "after", "never")
        for i, k in enumerate(kinds):
            kind[fp["_masks"][k]] = i
        # after / never: it does not happen; unknown (not shown): the agent leaves the view within seen_s (eventual,
        # 2026-11-29: a failure = it leaves the view without the head; still in view at the video's end: unknown)
        no = (kind == 2) | (kind == 3)
        if eventual:        # (2026-11-30) wrong only if the agent never does the head later in the video (any time)
            no = no & ~hand_rules.eventual_targets(t, H, S).to(device)
        lv = leave.to(device)
        need = int(round((seen_s if seen_s is not None else H / 10) * 10))
        seen = torch.ones_like(lv, dtype=torch.bool) if eventual else (lv >= need)   # eventual: every failure
        print(f"[Keyframes] it does not happen on {int(no.sum())} rows; the outcome is not seen on "
              f"{int((no & ~seen).sum())} of them (dropped)")
        rows = torch.nonzero(no & seen).flatten().tolist()
        rng.shuffle(rows)
        kind = kind.cpu().tolist()
        per_agent = {}
        for i in rows:                                                   # one random failing row per agent
            per_agent.setdefault((meta[i][0], meta[i][1]), i)
        picked = rng.sample(sorted(per_agent.values()), min(num, len(per_agent)))
        for i in picked:
            v, n, tt, _first = meta[i]
            k = kinds[kind[i]]
            acts = sorted((int(f), sel_names[j]) for j, f in enumerate(nxt[i].tolist()) if f < H)
            why = ("no Jun later (only before)" if k == "after" else "never Jun") + "; next: " + \
                (", ".join(f"{a} {f / 10:.1f} s" for f, a in acts[:3]) if acts else "nothing new")
            stay = int(leave[i])
            why += "; in view " + (f"{stay / 10:.1f} s" if stay < hand_rules.LEAVE_NEVER else "to the end")
            cases.append((v, n, tt, f"{k}_{vids[v]}_a{n}_f{tt}", why, k))
        print(f"[Keyframes] {len(rows)} rows where it never happens, {len(per_agent)} agents; "
              f"{sum(c[5] != 'missed' for c in cases)} failures shown")
    return cases, why_at


def render_cases(cases, vids, cfg, dataset, out_dir, head, why_at=None, groups=True, cam_only=True,
                 on_times=ON_TIMES, fail_times=FAIL_TIMES, fail_dir="fail"):
    """One image per frame of each case (`error_cases`; kind None: an onset) in out_dir[/<fail_dir>|/missed]/<case>/
    (fail_dir: the failures' folder name);
    returns [{"case", "why", "kind"}]."""
    dataset = Path(dataset)
    atoms = utils_data.load_json(cfg["val_atom_file"])
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    label_names = [step05._atom_name(sig) for sig in unique_atoms]
    done = []
    for v, n, ref, case, why, k in cases:
        vid = vids[v]
        X = step05.build_video_tensor(atoms[vid], len(unique_atoms))
        tube = {i: uid for uid, i in step05.video_agent_ids(atoms[vid]).items()}.get(n)
        num_frames = len(residual_clips.sumo_render._video(dataset, vid)[1]["frames"])
        group = "missed" if k == "missed" else "fail" if k else None
        sub = fail_dir if group == "fail" else group
        case_dir = out_dir / sub / case if groups and group else out_dir / case
        for j, s in enumerate(fail_times if group == "fail" else on_times):
            f = ref + int(round(s * 10))
            if not 1 <= f <= num_frames:
                continue
            labs = [label_names[a].partition(":")[2] for a in torch.nonzero(X[min(f, X.shape[0] - 1), n]).flatten().tolist()]
            car = f"car: {', '.join(labs) or 'not in view'}"
            if group == "fail":
                title = f"predicted {head}, {when_text(s, 'now')} | {why}\n{car}"
            elif group == "missed":
                title = f"{head} {when_text(s, 'onset')}, missed\n{car}"
            else:
                title = f"{head} {when_text(s, 'onset')}\n{car}"
            rich = why_at(v, n, f) if group == "missed" and why_at else None
            residual_clips.sumo_render.render(dataset, vid, f, case_dir / f"{j}_{s:+g}s.png", highlight=tube,
                                              title=title, cam_keep={tube} if cam_only else None, title_rich=rich)
        done.append({"case": str(case_dir.relative_to(out_dir)), "why": why, "kind": k})
        print(f"  {case_dir.relative_to(out_dir.parent)}")
    print(f"[Keyframes] {out_dir}")
    return done


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--kf_head", type=str, default="Car:Jun")
    parser.add_argument("--kf_mode", choices=["onsets", "failures", "missed", "errors"], default="onsets")
    parser.add_argument("--kf_times", type=str, default="-4,-3,-2,-1,0,1,2", help="onsets: s from the onset")
    parser.add_argument("--kf_rule", type=str, default=USER_RULE, help="failures: the rule (hand_rules syntax)")
    parser.add_argument("--kf_fail_times", type=str, default="-1,0,1,2,4",
                        help="failures: s from the predicting frame")
    parser.add_argument("--kf_num", type=int, default=None, help="cases (default: onsets 5, failures 100)")
    parser.add_argument("--kf_val_videos", type=int, default=None, help="val videos (default: onsets 200, failures all)")
    parser.add_argument("--kf_seen_s", type=float, default=None,
                        help="failures: a failure only if the agent stays in view this many s after the prediction "
                             "(else the outcome is unknown; default: the horizon)")
    parser.add_argument("--kf_scope", type=str, default="",
                        help="rule modes: only rows / onsets where this condition holds (as hand_rules --hr_scope)")
    parser.add_argument("--kf_eventual", type=str, default="False",
                        help="rule modes, no timing (as hand_rules --hr_eventual): missed = onsets with no rule row of "
                             "the agent before them (after its previous onset)")
    parser.add_argument("--kf_lead", type=int, default=10,
                        help="eventual: an onset counts only if the agent is in view in each of the this many frames "
                             "before it; a rule row predicts it only this early (as hand_rules --hr_lead)")
    parser.add_argument("--kf_seed", type=int, default=0)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    fail, missed = args.kf_mode in ("failures", "errors"), args.kf_mode in ("missed", "errors")
    ruled = fail or missed
    on_times = [float(x) for x in args.kf_times.split(",")]                 # onsets and missed: s from the onset
    fail_times = [float(x) for x in args.kf_fail_times.split(",")]          # failures: s from the prediction
    num = args.kf_num or (5 if args.kf_mode == "onsets" else 50)
    if len(on_times) < 5 or len(fail_times) < 5:
        raise ValueError("at least 5 frames per case")
    cfg = step05.get_cfg(config.get_step_05_input(args))
    device = cfg["device"]
    training_data = step05.load_training_data(cfg)
    model = step05.build_rule_net(training_data, cfg, 1).to(device)
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    h = names.index(args.kf_head)
    head_mask = training_data["target_heads"].to(device)
    possible = step05.class_possible(training_data, vocab, device)
    S, w = model.slot_size, int(cfg.get("clause_slots", 1))
    H = int(max(model.windows))
    nv = args.kf_val_videos if args.kf_val_videos is not None else (0 if ruled else 200)
    ids = sorted(training_data["val_videos"])[:nv or None]
    rng = random.Random(args.kf_seed)
    why_at = None

    if not ruled:
        d = collect(head_rows(model, training_data, ids, h, possible, head_mask, S, w, device, "val"), model,
                    torch.zeros(1, dtype=torch.long, device=device))
        onsets = sorted({(int(v), int(n), int(t + f)) for v, n, t, f in d["meta"][d["y"]].tolist()})
        cases = [(v, n, t, f"{d['vids'][v]}_a{n}_f{t}", "", None) for v, n, t in rng.sample(onsets, min(num, len(onsets)))]
        print(f"[Keyframes] {len(onsets)} onsets of {args.kf_head} in {len(ids)} val videos; {len(cases)} shown")
    else:
        lit_of = {step05_mine.literal_text(model, names, m): m for m in range(model.num_literals)}
        args.kf_rule = hand_rules.resolve(args.kf_rule, "rules")
        args.kf_scope = hand_rules.resolve(args.kf_scope, "scope")
        spec = args.kf_rule + (f"; {args.kf_scope}" if args.kf_scope else "")
        tl_lits = hand_rules.tl_literals(spec)
        ext_lits = hand_rules.ext_literals(spec)
        extra = hand_rules.BOX_LITS + tl_lits + ext_lits
        # several rules (";"): the prediction is their union (2026-11-28)
        rules, rule_labels = hand_rules.parse_rules(args.kf_rule, {**lit_of, **{b: None for b in extra}})
        scope = (hand_rules.parse_rules(args.kf_scope, {**lit_of, **{b: None for b in extra}})[0][0]
                 if args.kf_scope else None)
        lits = {x for r in rules + ([scope] if scope else []) for x in hand_rules.rule_literals(r)}
        used = sorted({lit_of[x] for x in lits if x in lit_of})
        col = {x: used.index(lit_of[x]) if x in lit_of else len(used) + extra.index(x) for x in lits}
        cls = args.kf_head.split(":")[0] + ":"
        sel = torch.tensor([a for a, nm in enumerate(names) if nm.startswith(cls) and a != h], device=device)
        sel_names = [names[a].split(":", 1)[1] for a in sel.tolist()]
        store = []
        d = collect(hand_rules.rows_next(model, training_data, ids, h, possible, head_mask, S, w, device, "val",
                                         sel, store), model, torch.tensor(used or [0], dtype=torch.long, device=device))
        d["F"] = d["F"][:, :len(used)]
        jun, arm = hand_rules.ext_sources(spec, args.dataset_path, args.output_dir / "rule_lab", device)
        bc, tl_h, leave, jc = hand_rules.box_columns(d, cfg, "val", training_data["num_atoms"], 0.02, 5, jun, arm,
                                                     ext_lits)
        d["F"] = torch.cat([d["F"], bc] + [hand_rules.tl_column(tl_h, x)[:, None] for x in tl_lits] + [jc], 1)
        t = split_tables(d, torch.arange(d["F"].shape[1]), device)
        nxt = torch.cat(store) if store else torch.zeros((0, len(sel)), dtype=torch.int16)
        m = torch.zeros(len(t["y"]), dtype=torch.bool, device=device)
        for r in rules:
            m |= hand_rules.rule_holds(t, r, col)
        in_scope = hand_rules.rule_holds(t, scope, col) if scope else torch.ones_like(m)
        if args.kf_eventual == "True":                                   # only frames with the agent in view
            in_scope = in_scope & hand_rules.box_visible(t, len(used))
        m = m & in_scope                                                 # --kf_scope: only its rows
        cases, why_at = error_cases(t, m, in_scope, rules, rule_labels, col, leave, nxt, sel_names, d["vids"], num, H,
                                    S, args.kf_eventual == "True", args.kf_head, rng, missed=missed, fail=fail,
                                    seen_s=args.kf_seen_s, lead=args.kf_lead,
                                    visible=hand_rules.box_visible(t, len(used)))

    # failures: one folder per rule (a short hash of its text), so runs of different rules do not mix
    mode_tag = {"failures": "fail", "missed": "missed", "errors": "errors"}.get(args.kf_mode)
    tag = f"_{mode_tag}_" + hashlib.md5((args.kf_rule + args.kf_scope + args.kf_eventual).encode()).hexdigest()[:6] \
        if ruled else ""
    # every run its own folder (the start time), so runs never mix
    out_dir = config.sync_dir(args, "keyframes_" + args.kf_head.replace(":", "_") + tag)
    done = render_cases(cases, d["vids"], cfg, args.dataset_path, out_dir, args.kf_head, why_at,
                        groups=args.kf_mode == "errors", cam_only=ruled, on_times=on_times, fail_times=fail_times)
    if ruled:
        utils_data.save_json({"rule": hand_rules.to_readable(args.kf_rule), "scope": hand_rules.to_readable(args.kf_scope), "eventual": args.kf_eventual,
                              "mode": args.kf_mode, "cases": done}, out_dir / "cases.json")


if __name__ == "__main__":
    main()
