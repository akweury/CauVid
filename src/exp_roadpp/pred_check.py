"""How accurate are the predicted predicates on a dataset without simulator truth (2026-12-01, the user: are the
predicates right on roadpp)? The arm_former predictions (and the jun_visible scope) against proxies from the labels
and the box geometry, the same proxies on SUMO and roadpp: the gap between the two is the sim2real loss (a proxy is
not the truth; on SUMO, where the truth is known, the report also scores the prediction and the proxy against it).

  predicate (arm_former)    proxy
  arm   own/opp/left/right/jun   VehLane|OutgoLane / IncomLane / XingFmLft / XingFmRht / Jun (later wins: Jun first)
  inc   on an incoming lane      it enters the junction later in the video (`arm_former.jun_targets`: future labels,
                                 for the check only)
  stop  stopped                  the Stop label (an input of the model: optimistic)
  ahead / lead20 / lead_stop     geo_ahead / geo_lead20 / geo_lead_stop (`geo3d`)
  jun:pred (frame)               jun:lab: another agent holds the Jun label

Rows: the vehicles with a box every --pc_step frames of the first --pc_videos val videos. Per pair: rows with both
known, agreement, balanced accuracy (the proxy as the reference), the confusion matrix.

    ./run_roadpp_docker.sh --gpu 3 --pred_check -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
    ./run_roadpp_docker.sh --gpu 3 --pred_check -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab \\
        --pc_model_exp sumo_maps_v8 --pc_ref <the SUMO run's pred_check.json>
Writes <output_dir>/sync/<date-time>_pred_check/pred_check.md / .json (--pc_ref: the other run's numbers beside).
"""
import json
import types
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import arm_former as af, config, geo3d, hand_rules as hr, jun_visible, step05, utils_data, \
    utils_pipe

ARM_PROXY = (("own", ("VehLane", "OutgoLane")), ("opp", ("IncomLane",)), ("left", ("XingFmLft",)),
             ("right", ("XingFmRht",)), ("jun", ("Jun",)))
YESNO = ("no", "yes")
PAIRS = {"arm": af.CLASSES, "inc": YESNO, "stop": YESNO, "ahead": YESNO, "lead20": YESNO, "lead_stop": YESNO,
         "jun_scope": YESNO}


def has_label(X, lab, names):
    idx = [i for nm in names for i in lab.get(nm, [])]
    return X[:, :, idx].any(dim=2) if idx else torch.zeros(X.shape[:2], dtype=torch.bool)


def arm_proxy(X, lab):
    """(T, N) long CLASSES index from the labels, -1 unknown."""
    out = torch.full(X.shape[:2], -1, dtype=torch.long)
    for cls, names in ARM_PROXY:
        out = torch.where(has_label(X, lab, names), torch.tensor(af.CLASSES.index(cls)), out)
    return out


class Conf:
    """Confusion matrices (rows: reference, columns: compared) of named pairs."""

    def __init__(self):
        self.m = {}

    def add(self, name, classes, pred, ref):
        k = len(classes)
        c = self.m.setdefault(name, {"classes": list(classes), "conf": torch.zeros((k, k), dtype=torch.long),
                                     "rows": 0})
        c["rows"] += len(pred)
        ok = (pred >= 0) & (ref >= 0)
        c["conf"] += torch.bincount(ref[ok] * k + pred[ok], minlength=k * k).view(k, k)

    def summary(self):
        out = {}
        for name, c in self.m.items():
            m = c["conf"]
            n = int(m.sum())
            rec = m.diag().float() / m.sum(1).clamp(min=1)
            pres = m.sum(1) > 0
            out[name] = {"rows": c["rows"], "n": n, "agreement": float(m.diag().sum()) / max(n, 1),
                         "bal_acc": float(rec[pres].mean()) if pres.any() else 0.0, "classes": c["classes"],
                         "confusion": [[float(x) / max(int(r.sum()), 1) for x in r] for r in m]}
        return out


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--pc_videos", type=int, default=100, help="val videos (the first)")
    parser.add_argument("--pc_step", type=int, default=5, help="every this many frames")
    parser.add_argument("--pc_model_exp", type=str, default="",
                        help="the models of this experiment (sim2real, e.g. sumo_maps_v8); default: this one's")
    parser.add_argument("--pc_ref", type=str, default="", help="another run's pred_check.json, shown beside")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    args.hr_model_exp = args.pc_model_exp
    cfg = step05.get_cfg(config.get_step_05_input(args))
    device = cfg["device"]
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    lab = geo3d.label_index(unique_atoms)
    jun_idx = lab.get("Jun", [])
    rule_lab, atom_idx = hr.model_source(args, cfg)
    pred = af.ArmPredictor(args.dataset_path, rule_lab / hr.ARM_MODEL, device, atom_idx)
    junv = jun_visible.JunVisibility(args.dataset_path, rule_lab / jun_visible.MODEL_FILE, atom_idx)
    dataset = Path(args.dataset_path)
    sim = (dataset / "meta" / "world").exists()
    atoms = utils_data.load_json(cfg["val_atom_file"])
    boxes = torch.load(cfg["val_box_file"], map_location="cpu")
    vs_proxy, vs_truth = Conf(), Conf()
    heads = ["arm", "inc", "stop", "ahead", "lead20", "lead_stop"]
    for vid in tqdm(sorted(atoms)[:args.pc_videos], desc="pred_check"):
        X = step05.build_video_tensor(atoms[vid], len(unique_atoms))
        if X.shape[0] < 2:
            continue
        vb, classes, has = step05._agent_boxes(boxes, vid, atoms[vid], X)
        ego = step05.video_agent_ids(atoms[vid]).get(None)
        veh = torch.tensor([c not in geo3d.NON_VEHICLE for c in classes], dtype=torch.bool)
        frames = list(range(args.pc_step, X.shape[0], args.pc_step))
        nt = [(int(a), f) for f in frames for a in torch.nonzero(has[f] & veh).flatten().tolist()]
        if nt:
            n = torch.tensor([a for a, _ in nt])
            t = torch.tensor([f for _, f in nt])
            p = pred.head_rows(vid, atoms[vid], boxes, X, n, t, heads)
            vt = types.SimpleNamespace(X=X, has=has, classes=classes, ego_n=ego)
            inc_proxy = af.jun_targets(vt, jun_idx)[t, n]
            geo = geo3d.GeoVideo(X, vb, has, classes, lab).rows(n, t)
            proxy = {"arm": arm_proxy(X, lab)[t, n],
                     "inc": torch.where(inc_proxy == af.IGNORE, torch.tensor(-1), inc_proxy),
                     "stop": has_label(X, lab, ("Stop",))[t, n].long(),
                     "ahead": geo["geo_ahead"], "lead20": geo["geo_lead20"], "lead_stop": geo["geo_lead_stop"]}
            for h in heads:
                vs_proxy.add(h, PAIRS[h], p[h], proxy[h])
            if sim:
                truth = pred.head_truth_rows(vid, atoms[vid], n, t, ["ahead", "lead20", "lead_stop"])
                truth["arm"] = pred.rows(vid, atoms[vid], boxes, X, n, t, need_pred=False, need_gt=True)[:, 1]
                truth["inc"] = pred.truth_rows(vid, atoms[vid], n, t)[:, 3]
                for h in ("arm", "inc", "ahead", "lead20", "lead_stop"):
                    vs_truth.add(f"{h}: prediction", PAIRS[h], p[h], truth[h])
                    vs_truth.add(f"{h}: proxy", PAIRS[h], proxy[h], truth[h])
        # the scope, per frame: jun_visible against another agent's Jun label (any agent: per frame)
        fc = junv.frame_columns(vid, X, vb, classes, need_seen=False, need_pred=True)[:, 1]
        jl = has_label(X, lab, ("Jun",)).any(dim=1)
        f = torch.tensor([x for x in frames if has[x].any()], dtype=torch.long)
        if len(f):
            vs_proxy.add("jun_scope", YESNO, fc[f].long(), jl[f].long())

    res = {"exp": args.exp, "model_exp": args.pc_model_exp or args.exp, "sim": sim, "videos": args.pc_videos,
           "vs_proxy": vs_proxy.summary(), "vs_truth": vs_truth.summary() if sim else {}}
    ref = json.loads(Path(args.pc_ref).read_text()) if args.pc_ref else None
    md = [f"# Predicted predicates against proxies ({args.exp}, models of {res['model_exp']})", "",
          "Proxy = the reference (rows), the prediction compared (columns). Agreement / balanced accuracy on the rows "
          "where both are known." + (f" Beside: {ref['exp']} (--pc_ref)." if ref else ""), "",
          "| predicate vs proxy | rows | both known | agreement | balanced acc |"
          + (f" {ref['exp']} agreement | {ref['exp']} balanced acc |" if ref else ""),
          "|---|---|---|---|---|" + ("---|---|" if ref else "")]
    for h, s in res["vs_proxy"].items():
        r = (ref or {}).get("vs_proxy", {}).get(h)
        md.append(f"| {h} | {s['rows']} | {s['n']} | {s['agreement']:.3f} | {s['bal_acc']:.3f} |"
                  + (f" {r['agreement']:.3f} | {r['bal_acc']:.3f} |" if r else (" - | - |" if ref else "")))
    if sim:
        md += ["", "## Against the simulator truth (how good the prediction and the proxy are here)", "",
               "| compared with the truth | both known | agreement | balanced acc |", "|---|---|---|---|"]
        md += [f"| {h} | {s['n']} | {s['agreement']:.3f} | {s['bal_acc']:.3f} |" for h, s in res["vs_truth"].items()]
    md += ["", "## Confusion (rows: proxy, columns: prediction, row shares)"]
    for h, s in res["vs_proxy"].items():
        md += ["", f"{h}:", "", "| proxy \\ pred | " + " | ".join(s["classes"]) + " |",
               "|---|" + "---|" * len(s["classes"])]
        md += [f"| {c} | " + " | ".join(f"{x:.2f}" for x in row) + " |" for c, row in zip(s["classes"], s["confusion"])]
    out = config.sync_dir(args, "pred_check")
    (out / "pred_check.json").write_text(json.dumps(res, indent=1))
    (out / "pred_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[pred_check] wrote {out / 'pred_check.json'}")


if __name__ == "__main__":
    main()
