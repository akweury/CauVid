"""Two-hop prediction by composed rules vs the AtomFormer: the R3 brake cascade (2026-12-02, the user: rules should do
what needs several steps of reasoning). SUMO (or any data with the "ahead" role and lane locations).

The chain, from the ego's labels only (observable atoms, no simulator state):
    A = a vehicle further ahead in the ego's lane (location VehLane, not the ego's lead)
    B = the ego's lead (role "ahead": the nearest VehLane agent)
    hop 1  A starts braking -> B brakes (R3 of B: it sees A brake)
    hop 2  B starts braking -> the ego brakes (R3 of the ego)
The question at the moment A starts braking, before B does: will the ego brake within --cc_horizon frames?

Rule side, composed from one-hop statistics only (train videos; no two-hop label is used):
    p1 = P(B brake onset within --cc_hop frames | an other VehLane agent's brake onset, B moving, not braking)
    p2 = P(ego brake onset within --cc_hop frames | B brake onset, the ego moving, not braking)
    q0 = P(ego brake onset within the horizon | no cue) on the pool rows
    composed score of a pool row = p1 p2 + (1 - p1 p2) q0 if the cue (A's onset in the last --cc_cue frames)
                                   holds, else q0
  beside the direct two-hop rate on train (the same body, the two-hop label: what the composition should match).
Neural side: the AtomFormer's AV-Brake probability for the window nearest the horizon (and the 2 s window).
Pool (eval videos, val then test): the ego's rows with a lead B that neither brakes nor stands, the ego moving and
not braking, at least the horizon before the video's end; label: an ego AV-Brake onset within the horizon.
Reported: AP of former / composed rules / former + cue (out-of-fold logistic regression, by video) on the pool; on
the cue rows: the hit rate, the former's mean score and recall at its own threshold (flags = hits on the pool) vs the
composed rule's; the cascade events (cue onsets): the median warning time before the ego's brake for each.

    ./run_roadpp_docker.sh --gpu 3 --cascade -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor
Writes <output_dir>/sync/<time>_cascade/cascade.md / .json.
"""
import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import config, rule_lab, step05, utils_data, utils_pipe
from src.exp_roadpp.baselines import atom_former
from src.exp_roadpp.former_errors import ap

VEHICLES = ("Car", "MedVeh", "LarVeh", "Bus", "Mobike")


def onsets(x, min_off=10):
    """(T, N) bool onsets of (T, N) bool x: on at t, off in the min_off frames before (t = 0 is no onset)."""
    T = x.shape[0]
    prev = torch.zeros_like(x)
    for d in range(1, min_off + 1):
        prev[d:] |= x[:-d]
    out = x & ~prev
    out[0] = False
    return out


def within(ev, h):
    """(T, N) bool: an event of ev (T, N) in the frames t+1 .. t+h."""
    T = ev.shape[0]
    out = torch.zeros_like(ev)
    for d in range(1, h + 1):
        out[:T - d] |= ev[d:]
    return out


def recent(ev, h):
    """(T, N) bool: an event of ev in the frames t-h+1 .. t."""
    out = ev.clone()
    for d in range(1, h):
        out[d:] |= ev[:-d]
    return out


class Chain:
    """The chain quantities of one video from its atom tensor X (T, N, A) and roles (T, N, K)."""

    def __init__(self, X, roles, idx, k_ahead, cfg_cc):
        T, N, _ = X.shape
        anyof = lambda ids: X[:, :, ids].any(dim=2) if ids else torch.zeros((T, N), dtype=torch.bool)
        brake = anyof(idx["brake"]) | anyof(idx["av_brake"])
        stop = anyof(idx["stop"]) | anyof(idx["av_stop"])
        present = X.any(dim=2)
        vehlane = anyof(idx["vehlane"])
        egos = torch.nonzero(anyof(idx["av_any"]).any(dim=0)).flatten()
        self.ok = len(egos) == 1 and roles is not None
        if not self.ok:
            return
        e = int(egos[0])
        b_on = onsets(brake)
        lead = roles[:, e, k_ahead]                                 # (T,) the ego's lead, -1 none
        has = lead >= 0
        L = lead.clamp(min=0)
        t = torch.arange(T)
        lead_brake = has & brake[t, L]
        lead_stop = has & stop[t, L]
        lead_on = has & b_on[t, L]
        # the cue: an other VehLane agent (not the lead, not the ego) starts braking
        other = vehlane & b_on
        other[:, e] = False
        other[t, L] = other[t, L] & ~has                            # the lead itself does not count
        cue_on = other.any(dim=1)
        self.e, self.T = e, T
        self.ego_mov = X[:, e, idx["av_mov"]].any(dim=1) if idx["av_mov"] else ~stop[:, e]
        self.ego_brake, self.ego_on = brake[:, e], b_on[:, e]
        self.lead_free = has & ~lead_brake & ~lead_stop & present[t, L]
        self.lead_on, self.cue_on = lead_on, cue_on
        self.cue = recent(cue_on[:, None], cfg_cc["cue"])[:, 0]
        H, hop = cfg_cc["horizon"], cfg_cc["hop"]
        self.y = within(self.ego_on[:, None], H)[:, 0]
        self.y_hop2 = within(self.ego_on[:, None], hop)[:, 0]
        # the lead's brake onset within hop frames, with the same lead (a new lead is another vehicle)
        self.lead_hop = torch.zeros(T, dtype=torch.bool)
        for d in range(1, hop + 1):
            same = torch.zeros(T, dtype=torch.bool)
            same[:T - d] = (lead[d:] == lead[:T - d]) & lead_on[d:]
            self.lead_hop |= same
        self.pool = self.lead_free & self.ego_mov & ~self.ego_brake & (t < T - H)

    def one_hop_counts(self):
        """(n1, k1, n2, k2): hop 1 = cue rows (onset now) of a free lead -> lead brakes within hop; hop 2 = lead
        onsets while the ego moves, not braking -> ego brakes within hop."""
        m1 = self.cue_on & self.lead_free
        m2 = self.lead_on & self.ego_mov & ~self.ego_brake
        return int(m1.sum()), int((m1 & self.lead_hop).sum()), int(m2.sum()), int((m2 & self.y_hop2).sum())


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--cc_horizon", type=int, default=50, help="frames: will the ego brake within this")
    parser.add_argument("--cc_hop", type=int, default=20, help="frames of one hop (R3: 0.5-1.5 s)")
    parser.add_argument("--cc_cue", type=int, default=5, help="frames a cue onset stays a cue")
    parser.add_argument("--cc_videos", type=int, default=1500, help="eval videos (val, then test) at most")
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
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}: train it with rule_lab --lab_former")
    if "ahead" not in list(cfg["roles"]):
        raise ValueError(f"the cascade needs the role 'ahead' (cfg roles {cfg['roles']})")
    k_ahead = list(cfg["roles"]).index("ahead")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    A_lab = training_data["num_atoms"]
    find = lambda suffix, classes: [i for i, n in enumerate(names[:A_lab]) if any(n == f"{c}:{suffix}" for c in classes)]
    idx = {"brake": find("Brake", VEHICLES), "stop": find("Stop", VEHICLES), "vehlane": find("VehLane", VEHICLES),
           "av_brake": find("AV-Brake", ("av",)), "av_stop": find("AV-Stop", ("av",)), "av_mov": find("AV-Mov", ("av",)),
           "av_any": [i for i, n in enumerate(names[:A_lab]) if n.startswith("av:AV-")]}
    print("[Cascade] atoms: " + ", ".join(f"{k} {len(v)}" for k, v in idx.items()))
    if not idx["av_brake"] or not idx["vehlane"] or not idx["brake"]:
        raise ValueError(f"missing atoms: {idx}")
    head = idx["av_brake"][0]
    cc = {"horizon": args.cc_horizon, "hop": args.cc_hop, "cue": args.cc_cue}
    k_h = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - args.cc_horizon))
    k_2 = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - 20))
    print(f"[Cascade] former windows {former.windows}: horizon -> {former.windows[k_h]}, 2 s -> {former.windows[k_2]}")

    def chain_of(vid):
        video = training_data["videos"][vid]
        X = step05._video_from_cells(video, A_lab, "cpu")
        return Chain(X, step05.video_roles(video, "cpu"), idx, k_ahead, cc)

    # 1. one-hop statistics on train (the rules); the direct two-hop rate for reference
    n1 = k1 = n2 = k2 = 0
    pool_n = pool_y = cue_n = cue_y = 0
    for vid in tqdm(training_data["train_videos"], desc="Train (one hop)"):
        ch = chain_of(vid)
        if not ch.ok:
            continue
        a, b, c, d = ch.one_hop_counts()
        n1, k1, n2, k2 = n1 + a, k1 + b, n2 + c, k2 + d
        pool_n += int((ch.pool & ~ch.cue).sum()); pool_y += int((ch.pool & ~ch.cue & ch.y).sum())
        cue_n += int((ch.pool & ch.cue).sum()); cue_y += int((ch.pool & ch.cue & ch.y).sum())
    p1, p2 = k1 / max(n1, 1), k2 / max(n2, 1)
    q0 = pool_y / max(pool_n, 1)
    composed = p1 * p2 + (1 - p1 * p2) * q0
    direct = cue_y / max(cue_n, 1)
    rules = {"hop1": {"n": n1, "p": p1}, "hop2": {"n": n2, "p": p2}, "q0": q0, "composed": composed,
             "direct_two_hop_train": {"n": cue_n, "p": direct}}
    print(f"[Cascade] train: hop 1 p1 {p1:.3f} (n {n1}), hop 2 p2 {p2:.3f} (n {n2}), q0 {q0:.3f}; composed "
          f"{composed:.3f} vs direct two-hop {direct:.3f} (n {cue_n})")

    # 2. eval pool: the former's scores
    videos = (list(training_data["val_videos"]) + rule_lab.add_test_videos(training_data, cfg))[:args.cc_videos]
    S = {"y": [], "cue": [], "pH": [], "p2": [], "video": []}
    events = []                                    # cascade events: (vi, t0, positive, warn former, warn rules)
    with torch.no_grad():
        for vi, vid in enumerate(tqdm(videos, desc="Eval")):
            ch = chain_of(vid)
            if not ch.ok or not ch.pool.any():
                continue
            frames = torch.arange(1, ch.T)          # every frame: the warning times need the rows after B's brake too
            pH = torch.full((ch.T,), float("nan")); p2s = torch.full((ch.T,), float("nan"))
            for fr in frames.split(256):
                rows = step05._video_rows(former, training_data, vid, fr.to(device), device)
                if len(rows["inputs"]) == 0:
                    continue
                sel = rows["rows"][:, 1] == ch.e
                if not sel.any():
                    continue
                probs = former.window_probs(former.forward_rows(rows))[sel]
                tt = rows["rows"][sel, 0].cpu()
                pH[tt] = probs[:, k_h, head].cpu()
                p2s[tt] = probs[:, k_2, head].cpu()
            ok = ch.pool & ~torch.isnan(pH)
            for key, val in (("y", ch.y[ok]), ("cue", ch.cue[ok]), ("pH", pH[ok]), ("p2", p2s[ok])):
                S[key].append(val)
            S["video"].append(torch.full((int(ok.sum()),), vi))
            for t0 in torch.nonzero(ch.cue_on & ok).flatten().tolist():
                pos = bool(ch.y[t0])
                t_brake = (t0 + 1 + int(torch.nonzero(ch.ego_on[t0 + 1:]).flatten()[0])) if pos else None
                events.append({"video": vi, "t0": t0, "positive": pos, "t_brake": t_brake,
                               "former_curve": pH[t0:(t_brake or t0 + args.cc_horizon)].tolist()})
    d = {k: torch.cat(v).numpy() for k, v in S.items()}
    y, cue = d["y"].astype(int), d["cue"].astype(bool)
    rule_score = np.where(cue, composed, q0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.c_[logit(d["pH"]), cue.astype(float)]
    combo = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, d["video"]):
        combo[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    k = int(y.sum())
    thr = float(np.sort(d["pH"])[::-1][max(k - 1, 0)]) if k else 1.0
    res = {"settings": cc, "former_windows": {"horizon": former.windows[k_h], "two_s": former.windows[k_2]},
           "rules_train": rules,
           "pool": {"rows": int(len(y)), "hits": k, "cue_rows": int(cue.sum()), "cue_hits": int(y[cue].sum())},
           "ap": {"former_horizon": ap(y, d["pH"]), "former_2s": ap(y, d["p2"]), "composed_rules": ap(y, rule_score),
                  "former_plus_cue": ap(y, combo)},
           "cue_rows": {"hit_rate_eval": float(y[cue].mean()) if cue.any() else None, "composed_p": composed,
                        "former_mean_score": float(d["pH"][cue].mean()) if cue.any() else None,
                        "former_mean_score_non_cue_hits": float(d["pH"][~cue & (y == 1)].mean()) if (~cue & (y == 1)).any() else None,
                        "former_recall_at_thr": float((d["pH"][cue & (y == 1)] >= thr).mean()) if (cue & (y == 1)).any() else None,
                        "former_threshold": thr}}
    # warning times on the positive cascade events: the former's first frame >= its threshold; the rules warn at t0
    # if the composed probability is at least the former's threshold (the same operating point)
    warn_f = [ (ev["t_brake"] - (ev["t0"] + next((i for i, p in enumerate(ev["former_curve"]) if p >= thr), None)))
               / 10 for ev in events if ev["positive"]
               and next((i for i, p in enumerate(ev["former_curve"]) if p >= thr), None) is not None]
    pos_events = [ev for ev in events if ev["positive"]]
    res["events"] = {"cascade_events": len(events), "positive": len(pos_events),
                     "former_warned": len(warn_f) / max(len(pos_events), 1),
                     "former_median_warning_s": float(np.median(warn_f)) if warn_f else None,
                     "rules_warned": 1.0 if composed >= thr else 0.0,
                     "rules_median_warning_s": float(np.median([(ev["t_brake"] - ev["t0"]) / 10 for ev in pos_events]))
                     if pos_events and composed >= thr else None}
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    md = ["# Two-hop brake cascade: composed rules vs the AtomFormer", "",
          f"Chain: an other vehicle in the ego's lane (A) starts braking -> the ego's lead (B) brakes -> the ego brakes; "
          f"question at A's onset (B not yet braking): an ego brake within {args.cc_horizon} frames. Rules: two one-hop "
          f"rules from train, composed (no two-hop label); former window {former.windows[k_h]} frames.", "",
          "## One-hop rules (train)", "",
          f"hop 1 (A brakes -> B brakes within {args.cc_hop} frames): p1 {p1:.3f} (n {n1}); hop 2 (B brakes -> ego brakes "
          f"within {args.cc_hop}): p2 {p2:.3f} (n {n2}); no cue q0 {q0:.3f}", "",
          f"composed {composed:.3f} vs the direct two-hop rate on train {direct:.3f} (n {cue_n}): the composition "
          f"{'matches' if abs(composed - direct) < 0.05 else 'differs from'} the two-hop truth", "",
          "## Eval pool", "",
          f"rows {res['pool']['rows']}, hits {k}; cue rows {res['pool']['cue_rows']} (hits {res['pool']['cue_hits']}, "
          f"rate {fmt(res['cue_rows']['hit_rate_eval'])})", "",
          "| scorer | AP |", "|---|---|"] + [f"| {k_} | {fmt(v)} |" for k_, v in res["ap"].items()] + ["",
          f"On the cue rows: former mean score {fmt(res['cue_rows']['former_mean_score'])} (non-cue hits "
          f"{fmt(res['cue_rows']['former_mean_score_non_cue_hits'])}), its recall at its threshold {thr:.3f}: "
          f"{fmt(res['cue_rows']['former_recall_at_thr'])}; composed rule {composed:.3f} "
          f"({'above' if composed >= thr else 'below'} that threshold)", "",
          f"Cascade events {len(events)}, positive {len(pos_events)}: the former warns on {fmt(res['events']['former_warned'])} "
          f"of them, median {fmt(res['events']['former_median_warning_s'])} s before the ego's brake; the composed rule "
          + (f"warns on all at A's onset, median {fmt(res['events']['rules_median_warning_s'])} s before"
             if composed >= thr else "stays below the former's threshold"), ""]
    rep = config.sync_dir(args, "cascade")
    utils_data.save_json({k_: v for k_, v in res.items()}, rep / "cascade.json")
    (rep / "cascade.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Cascade] {rep}/cascade.md / .json")


if __name__ == "__main__":
    main()
