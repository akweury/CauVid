"""(2026-12-17) Rules on CLEVR-Hans3 without interventions (step 1 of the static-image experiment, paper A): one head
per class over the image atoms of clevr_hans.py, the rule search of prim_rules (beam search, strict dominance,
representative slots), a val keep test and the precise R (train + val pooled, <= 20 rules, >= 1 new image: the ROAD++
default since 2026-12-17). Prediction: the class whose R fires with the highest pooled precision. Baseline: a GBM on
the same atoms. Test = the unconfounded split: a shortcut rule (the large cube gray, the small sphere metal) shows as
a test drop. Interventions come in step 3.

  python -m src.exp_clevr.clevr_rules --atoms /storage-01/ml-jsha/CauVid_output/clevr_hans3/atoms
Writes <sync>/<time>_clevr_rules_h3/{report.md, rules.json}.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from src.exp_clevr import clevr_hans as C
from src.exp_roadpp import prim_rules as PR

INT_SAMPLES = []    # (2026-12-17) every queried intervention: (atoms, the generator's class; 3 = none) - the fair GBM
NONE_CLASS = 3


def _record(atoms, objs):
    g = C.gt_classes(objs)
    INT_SAMPLES.append((np.asarray(atoms, bool), g[0] if len(g) == 1 else NONE_CLASS))


CONFOUNDERS = C.CONF["h3"]          # (attribute, on the object size, shape); configure_variant() sets the variant's


def configure_variant(atoms_dir):
    """(2026-12-17) H3 / H7: the atoms' meta.json (variant, the calibrated relation / half readings, the root)."""
    global CONFOUNDERS
    mp = Path(atoms_dir) / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {"variant": "h3"}
    C.configure(meta)
    CONFOUNDERS = C.CONF[C.CFG["variant"]]
    return meta


def pr_defaults():
    """prim_rules' argument defaults (its parser is built inside main): the search reads them."""
    from src.exp_roadpp import utils_pipe

    class _Got(Exception):
        pass

    orig = utils_pipe.parse_args

    def grab(parser):
        raise _Got(parser)
    utils_pipe.parse_args = grab
    try:
        PR.main()
    except _Got as e:
        parser = e.args[0]
    finally:
        utils_pipe.parse_args = orig
    return argparse.Namespace(**{a.dest: a.default for a in parser._actions if a.dest != "help"})


def load(atoms_dir, split):
    d = np.load(Path(atoms_dir) / f"{split}_atoms.npz")
    X = np.unpackbits(d["X"], axis=1)[:, :int(d["n_atoms"])].astype(bool)
    return X, d["y"]


def fire(R, X):
    """(N,) bool: some rule of R (tuples of atom indices) holds."""
    out = np.zeros(len(X), bool)
    for r in R:
        out |= X[:, list(r)].all(1)
    return out


def rule_fires(r, X):
    return X[:, list(r)].all(1)


def precise_r(cands, X, y, hp_grid, beta, hp_max, min_new, min_imgs):
    """The precise R on one evidence set (rows X, labels y): eligible = precision >= hp and >= min_imgs positives;
    greedy by new positives while the union stays >= hp; hp from the grid by F-beta. -> (R, hp, report)."""
    F = np.stack([rule_fires(r, X) for r in cands], 1) if cands else np.zeros((len(X), 0), bool)
    tp, fp = (F & y[:, None]).sum(0), (F & ~y[:, None]).sum(0)
    prec = tp / np.maximum(tp + fp, 1)
    best = None
    tried = []
    for hp in sorted(hp_grid, reverse=True):
        elig = [i for i in range(len(cands)) if prec[i] >= hp and tp[i] >= min_imgs]
        sel, cur = [], np.zeros(len(X), bool)
        left = sorted(elig, key=lambda i: (-tp[i], -prec[i]))
        while len(sel) < hp_max and left:
            gains = sorted(((int((F[:, i] & y & ~cur).sum()), prec[i], i) for i in left), reverse=True)
            took = False
            for g, _p, i in gains[:50]:
                if g < min_new:
                    break
                u = cur | F[:, i]
                if (u & y).sum() / max(u.sum(), 1) >= hp:
                    sel.append(i)
                    cur = u
                    left.remove(i)
                    took = True
                    break
            if not took:
                break
        rc = (cur & y).sum() / max(y.sum(), 1)
        pc = (cur & y).sum() / max(cur.sum(), 1)
        b2 = beta ** 2
        f = (1 + b2) * pc * rc / max(b2 * pc + rc, 1e-9) if sel else -1.0
        tried.append({"hp": hp, "eligible": len(elig), "R": len(sel), "recall": float(rc), "precision": float(pc),
                      "f": float(f)})
        if best is None or f > best[0]:
            best = (f, hp, sel)
    _f, hp, sel = best
    return [cands[i] for i in sel], [float(prec[i]) for i in sel], hp, tried


def equivalents(r, kept, F_kept, Xe):
    """Step 2 (observation): the kept rules that fire on exactly the same evidence images as r - the data cannot
    tell them apart; every other kept rule differs on some image and is decided by the data."""
    f = rule_fires(r, Xe)
    return [kept[i] for i in np.nonzero((F_kept == f[:, None]).all(0))[0]]


def intervene_set(E, c, scenes, img_idx, k, n_imgs, rng):
    """Step 3 (interventions): candidate interventions = one attribute of one object changed, or the object removed,
    in up to n_imgs evidence images where E fires; the rules' own predictions on them are free (no query). Greedy:
    ask the generator (the class rule) about the intervention that splits the surviving rules most evenly, drop the
    rules it contradicts; until no intervention splits them or k queries. -> (survivors, queries)."""
    if len(E) < 2:
        return list(E), []
    imgs = rng.choice(img_idx, min(n_imgs, len(img_idx)), replace=False)
    scs, desc = [], []
    for i in imgs:
        objs = scenes[i]["objects"]
        for j, o in enumerate(objs):
            for slot, vals in C.SLOTS:
                for v in vals:
                    if v != o[slot]:
                        scs.append(C.intervene(objs, j, **{slot: v}))
                        desc.append(f"image {scenes[i]['image']}: object {j} ({o['size']} {o['color']} {o['material']} "
                                    f"{o['shape']}) {slot} -> {v}")
            scs.append(C.intervene(objs, j, remove=True))
            desc.append(f"image {scenes[i]['image']}: object {j} ({o['size']} {o['color']} {o['material']} "
                        f"{o['shape']}) removed")
    A = np.stack([C.scene_atoms(x) for x in scs])
    P = np.stack([rule_fires(r, A) for r in E], 1)            # (interventions, rules): the rules' predictions
    alive, queries = list(range(len(E))), []
    while len(queries) < k and len(alive) > 1:
        nf = P[:, alive].sum(1)
        split = np.minimum(nf, len(alive) - nf)
        b = int(np.argmax(split))
        if split[b] == 0:
            break
        ans = c in C.gt_classes(scs[b])
        _record(A[b], scs[b])
        before = len(alive)
        alive = [e for e in alive if bool(P[b, e]) == ans]
        queries.append({"intervention": desc[b], "class_kept": bool(ans), "rules_before": before,
                        "rules_after": len(alive)})
    return [E[e] for e in alive], queries


_NAMES, _IX = [], {}                    # the atom names (set in main): attribute generalisation
SLOT_OF = {v: sl for sl, vals in C.SLOTS for v in vals}


def _parse(name):
    """atom name -> (kind, combo values, suffix) for combo atoms (any / cnt / left / right), else None."""
    kind, rest = name.split(":", 1) if ":" in name else (None, None)
    if kind not in ("any", "cnt", "left", "right"):
        return None
    combo, suf = (rest.split(">=", 1)[0], ">=" + rest.split(">=", 1)[1]) if ">=" in rest else (rest, "")
    return kind, combo.split("&"), suf


def generalisations(j):
    """(2026-12-17, the attribute-level generalisation) [(atom j', the dropped value)]: atom j with one attribute of
    its object description dropped (any:large&gray&cube -> any:large&cube), if that atom exists."""
    pr = _parse(_NAMES[j])
    if pr is None or len(pr[1]) < 2:
        return []
    kind, vals, suf = pr
    out = []
    for v in vals:
        nm = f"{kind}:{'&'.join(x for x in vals if x != v)}{suf}"
        if nm in _IX:
            out.append((_IX[nm], v))
    return out


def cost(h):
    """Description length of a rule: its literals, then its attribute values (the Occam order)."""
    return (len(h), sum(len(_parse(_NAMES[j])[1]) if _parse(_NAMES[j]) else 1 for j in h))


def literal_tests(r, c, scenes, img_idx, Xe, ye, hp, k, names):
    """Step 3b (2026-12-17): is each literal of r - and each attribute of its object description - a cause? Per
    literal j and candidate replacement (none = drop j; j' = j with one attribute dropped) an intervention on one
    evidence image that makes j false, j' (if any) and every other literal still true: for a dropped attribute only
    that attribute of one object is changed (gray -> red, not the cube removed: that would remove the large cube too).
    If the generator keeps the class and the replaced rule stays precise on the evidence (>= hp), it replaces r. Until
    nothing changes or k queries. -> (rule, queries)."""
    r, queries, asked = tuple(r), [], set()
    changed = True
    while changed and len(queries) < k:
        changed = False
        cands = [(j, None, None) for j in r if len(r) > 1] + [(j, g, v) for j in r for g, v in generalisations(j)]
        for j, g, v in cands:
            if (j, g) in asked:
                continue
            asked.add((j, g))
            rest = tuple(x for x in r if x != j)
            new_r = tuple(sorted(rest + ((g,) if g is not None else ())))
            need = list(new_r)
            found = None
            for i in img_idx:
                objs = scenes[i]["objects"]
                if g is None:
                    edits = [(o_, {"remove": True}) for o_ in range(len(objs))]
                    edits += [(o_, {slot: w}) for o_ in range(len(objs)) for slot, vals in C.SLOTS for w in vals
                              if w != objs[o_][slot]]
                else:                   # only the dropped attribute changes
                    sl = SLOT_OF[v]
                    edits = [(o_, {sl: w}) for o_ in range(len(objs)) if objs[o_][sl] == v
                             for w in dict(C.SLOTS)[sl] if w != v]
                for o_, kw in edits:
                    new = C.intervene(objs, o_, **kw)
                    A = C.scene_atoms(new)
                    if not A[j] and A[need].all():
                        found = (i, o_, kw, new)
                        break
                if found:
                    break
            if found is None:
                continue
            i, o_, kw, new = found
            ans = c in C.gt_classes(new)
            _record(C.scene_atoms(new), new)
            o = scenes[i]["objects"][o_]
            what = "removed" if "remove" in kw else ", ".join(f"{a} -> {b}" for a, b in kw.items())
            f = rule_fires(new_r, Xe)
            prec = float((f & ye).sum() / max(f.sum(), 1))
            ok = bool(ans and prec >= hp)
            queries.append({"intervention": f"image {scenes[i]['image']}: object {o_} ({o['size']} {o['color']} "
                                            f"{o['material']} {o['shape']}) {what}",
                            "literal": names[j] + ("" if g is None else f" -> {names[g]}"), "class_kept": bool(ans),
                            "rest_precision": prec, "dropped": ok})
            if ok:
                r, changed = new_r, True
                break
            if len(queries) >= k:
                break
    return r, queries
def edit_pool(c, scenes, img_idx, n_imgs, rng):
    """All candidate interventions of step 3 (one attribute of one object changed, or the object removed) in up to
    n_imgs evidence images. -> (scenes, atoms, the generator's answer: class c kept)."""
    imgs = rng.choice(img_idx, min(n_imgs, len(img_idx)), replace=False)
    scs = []
    for i in imgs:
        objs = scenes[i]["objects"]
        for j, o in enumerate(objs):
            scs += [C.intervene(objs, j, **{slot: v}) for slot, vals in C.SLOTS for v in vals if v != o[slot]]
            scs.append(C.intervene(objs, j, remove=True))
    return scs, np.stack([C.scene_atoms(x) for x in scs])


def random_queries(r, E, c, scenes, img_idx, n, n_imgs, rng, Xe, ye, hp):
    """Ablation (2026-12-17): n random queries instead of the chosen ones, from the same edit pool and in the same
    number. Hypotheses = the equivalents E plus every one-literal-shorter rule of them still >= hp on the evidence (what
    the literal tests can reach); pick the one with the fewest contradicted answers, then the shortest, then the most
    precise. -> (rule, samples [(atoms, class)])."""
    H = {tuple(e) for e in E}
    for e in list(H):                   # one literal dropped, or one attribute of a literal (2026-12-17)
        alts = [tuple(x for x in e if x != j) for j in e if len(e) > 1]
        alts += [tuple(sorted([x for x in e if x != j] + [g])) for j in e for g, _v in generalisations(j)]
        for sub in alts:
            if sub and sub not in H:
                f = rule_fires(sub, Xe)
                if (f & ye).sum() / max(f.sum(), 1) >= hp:
                    H.add(sub)
    H = sorted(H)
    if n == 0 or len(img_idx) == 0:      # (2026-12-17) no query: the Occam control (shortest description, then
        def key0(h):                    # the most precise)
            f = rule_fires(h, Xe)
            return (*cost(h), -float((f & ye).sum() / max(f.sum(), 1)))
        return min(H, key=key0), []
    scs, A = edit_pool(c, scenes, img_idx, n_imgs, rng)
    b = rng.choice(len(scs), min(n, len(scs)), replace=False)
    ans = np.array([c in C.gt_classes(scs[i]) for i in b])
    samples = []
    for i in b:
        g = C.gt_classes(scs[i])
        samples.append((A[i].astype(bool), g[0] if len(g) == 1 else NONE_CLASS))

    def key(h):
        f = rule_fires(h, Xe)
        return (int((rule_fires(h, A[b]) != ans).sum()), *cost(h), -float((f & ye).sum() / max(f.sum(), 1)))
    return min(H, key=key), samples


def gbm_fit_eval(data, Xi, yi, wt, ovr=True):
    """GBM on train + the intervened images (weight wt). ovr (2026-12-17): one binary GBM per class (an image of no
    class is a negative of every class; a multiclass GBM with a 4th class of <= 6 images collapsed: test 0.46), the
    class with the highest probability. -> (accuracy per split, test prediction counts per class)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xg = np.concatenate([data["train"][0].astype(np.uint8), Xi]) if len(Xi) else data["train"][0].astype(np.uint8)
    yg = np.concatenate([data["train"][1], yi]) if len(Xi) else data["train"][1]
    sw = np.r_[np.ones(len(data["train"][0])), np.full(len(Xi), wt)]
    if ovr:
        cls = sorted(int(c) for c in np.unique(data["train"][1]))
        ms = [HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xg, yg == c, sample_weight=sw) for c in cls]
        pred = {s: np.array(cls)[np.stack([m.predict_proba(data[s][0].astype(np.uint8))[:, 1] for m in ms], 1).argmax(1)]
                for s in ("val", "test")}
    else:
        gi = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xg, yg, sample_weight=sw)
        pred = {s: gi.predict(data[s][0].astype(np.uint8)) for s in ("val", "test")}
    return ({s: float((pred[s] == data[s][1]).mean()) for s in pred},
            np.bincount(pred["test"].astype(int), minlength=NONE_CLASS + 1).tolist())


def qinfo(q):
    """The effect of one query: rules left (step 3) or the literal's verdict (step 3b)."""
    if "rules_before" in q:
        return f"({q['rules_before']} -> {q['rules_after']} rules)"
    return f"(literal {'dropped' if q.get('dropped') else 'kept'}; rest precision " \
           f"{q['rest_precision']:.3f})"


def true_rule_atoms(c, names):
    """The generator's rule of class c as atoms (any:<object 1> & any:<object 2>), for the diagnosis only."""
    ix = {n: i for i, n in enumerate(names)}
    try:
        return tuple(sorted(ix[n] for n in C.TRUE_ATOMS[C.CFG["variant"]][c]))
    except KeyError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms", default="/storage-01/ml-jsha/CauVid_output/clevr_hans3/atoms")
    ap.add_argument("--sync", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync",
                    help="the results folder sync_results.sh pulls")
    ap.add_argument("--max_len", type=int, default=3)
    ap.add_argument("--min_prec", type=float, default=0.7, help="val precision of a kept rule")
    ap.add_argument("--min_val", type=int, default=2, help="val positives of a kept rule")
    ap.add_argument("--hp_select", default="0.9,0.85,0.8,0.75")
    ap.add_argument("--hp_beta", type=float, default=0.5)
    ap.add_argument("--hp_max", type=int, default=20)
    ap.add_argument("--min_new", type=int, default=1)
    ap.add_argument("--min_imgs", type=int, default=3, help="pooled positives of an eligible rule")
    ap.add_argument("--pool", default="True", choices=["True", "False"], help="R on train + val (else val)")
    ap.add_argument("--gbm", default="True", choices=["True", "False"])
    ap.add_argument("--tag", default="h3")
    ap.add_argument("--root", default=None, help="the scenes (default: the atoms' meta.json, else CLEVR-Hans3)")
    ap.add_argument("--interventions", default="True", choices=["True", "False"])
    ap.add_argument("--int_k", type=int, default=10, help="generator queries per class at most")
    ap.add_argument("--int_imgs", type=int, default=20, help="evidence images the candidate interventions edit")
    ap.add_argument("--gbm_int_weights", default="1,10,100,1000",
                    help="sample weights of the intervened images in the fair GBM")
    ap.add_argument("--rand_seeds", default="0,1,2,3,4",
                    help="ablation: per seed the same number of random queries from the same edit pool ('' = off)")
    ap.add_argument("--gbm_ovr", default="True", choices=["True", "False"],
                    help="one binary GBM per class (else one multiclass GBM with a 'no class' class)")
    ap.add_argument("--int_literals", default="True", choices=["True", "False"],
                    help="step 3b: per literal of the chosen rule an intervention that makes only it false")
    a = ap.parse_args()
    t0 = time.time()
    global NONE_CLASS
    meta = configure_variant(a.atoms)
    if a.root is None:
        a.root = meta.get("root", "/storage-01/ml-jsha/CauVid_Data/clevr_hans/CLEVR-Hans3")
    names = json.loads((Path(a.atoms) / "atom_names.json").read_text())
    _NAMES[:] = names
    _IX.clear()
    _IX.update({n_: i_ for i_, n_ in enumerate(names)})
    data = {s: load(a.atoms, s) for s in ("train", "val", "test")}
    args = pr_defaults()
    args.pr_max_len = a.max_len
    classes = sorted(int(c) for c in np.unique(data["train"][1]))
    NONE_CLASS = max(classes) + 1           # an intervened scene of no class (H3: 3, H7: 7)
    hp_grid = [float(x) for x in a.hp_select.split(",")]
    rep = {"args": vars(a), "n_atoms": len(names), "classes": {}}
    scores = {s: np.zeros((len(data[s][0]), len(classes))) for s in ("val", "test")}
    scores_i = {s: np.zeros((len(data[s][0]), len(classes))) for s in ("val", "test")}
    scenes = C.load_split(a.root, "train")[0] if a.interventions == "True" else None
    rng = np.random.default_rng(0)
    n_queries = 0
    seeds = [int(x) for x in a.rand_seeds.split(",") if x.strip()] if a.interventions == "True" else []
    scores_r = {sd: {s: np.zeros((len(data[s][0]), len(classes))) for s in ("val", "test")} for sd in seeds}
    rand_samples = {sd: [] for sd in seeds}
    rand_rules = {sd: {} for sd in seeds}
    scores_o = {s: np.zeros((len(data[s][0]), len(classes))) for s in ("val", "test")}
    occam_rules = {}
    lines = [f"# CLEVR-{C.CFG['variant'].upper().replace('H', 'Hans')} rules, observation then interventions ({a.tag})", "",
             f"{len(names)} image atoms; train / val / test {len(data['train'][0])} / {len(data['val'][0])} / "
             f"{len(data['test'][0])} images; R on {'train + val pooled' if a.pool == 'True' else 'val'}.", ""]
    for c in classes:
        Xtr, ytr = data["train"][0], data["train"][1] == c
        keys = [("img", i) if ytr[i] else None for i in range(len(Xtr))]
        bits = PR.Bits(Xtr, keys, 1.0)
        cands = PR.search(bits, args)
        Xv, yv = data["val"][0], data["val"][1] == c
        Fv = np.stack([rule_fires(r, Xv) for r in cands], 1) if cands else np.zeros((len(Xv), 0), bool)
        vtp, vfp = (Fv & yv[:, None]).sum(0), (Fv & ~yv[:, None]).sum(0)
        kept = [cands[i] for i in range(len(cands)) if vtp[i] >= a.min_val and vtp[i] / max(vtp[i] + vfp[i], 1) >= a.min_prec]
        if a.pool == "True":
            Xe, ye = np.concatenate([Xtr, Xv]), np.concatenate([ytr, yv])
        else:
            Xe, ye = Xv, yv
        R, Rprec, hp, tried = precise_r(kept, Xe, ye, hp_grid, a.hp_beta, a.hp_max, a.min_new, a.min_imgs)
        txt = [" & ".join(names[j] for j in r) for r in R]
        res = {}
        for s in ("val", "test"):
            X_, y_ = data[s][0], data[s][1] == c
            f_ = fire(R, X_)
            res[s] = {"precision": float((f_ & y_).sum() / max(f_.sum(), 1)), "recall": float((f_ & y_).sum() / max(y_.sum(), 1))}
            for r, p in zip(R, Rprec):        # the class score: the best pooled precision of a firing rule
                scores[s][:, c] = np.maximum(scores[s][:, c], np.where(rule_fires(r, X_), p, 0.0))
        conf = CONFOUNDERS.get(c)
        n_conf = sum(bool(conf) and any(conf[0] in n.split(":", 1)[-1].split("&") and conf[2] in n for n in t.split(" & "))
                     for t in txt)
        rep["classes"][c] = {"candidates": len(cands), "kept": len(kept), "hp": hp, "hp_select": tried, "R": txt,
                             "R_prec_pooled": Rprec, "R_with_confounder": n_conf, **res}
        print(f"[clevr] class {c}: {len(cands)} candidates, {len(kept)} kept, R {len(R)} (hp {hp}; {n_conf} with the "
              f"confounder); val P/R {res['val']['precision']:.3f}/{res['val']['recall']:.3f}, test P/R "
              f"{res['test']['precision']:.3f}/{res['test']['recall']:.3f}; {time.time() - t0:.0f} s", flush=True)
        for t in txt[:8]:
            print(f"[clevr]   {t}", flush=True)
        lines += [f"## class {c + 1}" + (f" (confounder: {conf[1]} {conf[2]} {conf[0]} in train / val)" if conf else ""), "",
                  f"{len(cands)} candidates, {len(kept)} pass val, R {len(R)} at hp {hp}, {n_conf} with the confounder. "
                  f"Val P / R {res['val']['precision']:.3f} / {res['val']['recall']:.3f}; test P / R "
                  f"{res['test']['precision']:.3f} / {res['test']['recall']:.3f}.", ""]
        lines += [f"- `{t}` (pooled P {p:.3f})" for t, p in zip(txt, Rprec)] + [""]
        if a.interventions != "True":
            continue
        # steps 2 + 3: per rule of R its observational equivalents, then generator queries among them
        F_kept = np.stack([rule_fires(r, Xe) for r in kept], 1)
        R_i, P_i, recs = [], [], []
        ntr = len(Xtr)
        for r, p in zip(R, Rprec):
            E = equivalents(r, kept, F_kept, Xe)
            img_idx = np.nonzero(rule_fires(r, Xtr) & ytr)[0]
            surv, qs = intervene_set(E, c, scenes, img_idx, a.int_k, a.int_imgs, rng)
            n_queries += len(qs)
            pick = min(surv, key=cost) if surv else None        # survivors agree on every intervention: the shortest
            lit_q = []
            if pick is not None and a.int_literals == "True":
                pick, lit_q = literal_tests(pick, c, scenes, img_idx[:a.int_imgs], Xe, ye, hp, a.int_k, names)
                n_queries += len(lit_q)
                qs = qs + [dict(q, intervention=f"[literal {q['literal']}] {q['intervention']}") for q in lit_q]
            recs.append({"rule": " & ".join(names[j] for j in r), "equivalents": len(E),
                         "equivalent_rules": [" & ".join(names[j] for j in e) for e in E[:30]],
                         "queries": qs, "survivors": len(surv),
                         "chosen": None if pick is None else " & ".join(names[j] for j in pick)})
            if pick is not None:
                R_i.append(pick)
                P_i.append(p)
            if seeds:                 # control: no query, the shortest precise rule of the same hypotheses
                po_, _s = random_queries(r, E, c, scenes, img_idx, 0, a.int_imgs, None, Xe, ye, hp)
                occam_rules.setdefault(c, []).append(" & ".join(names[j] for j in po_))
                for s in ("val", "test"):
                    scores_o[s][:, c] = np.maximum(scores_o[s][:, c], np.where(rule_fires(po_, data[s][0]), p, 0.0))
            for sd in seeds:          # ablation: as many random queries from the same pool
                rr = np.random.default_rng(1000 + sd + 97 * c + 7919 * len(recs))
                pr_, smp = random_queries(r, E, c, scenes, img_idx, len(qs), a.int_imgs, rr, Xe, ye, hp)
                rand_samples[sd] += smp
                rand_rules[sd].setdefault(c, []).append(" & ".join(names[j] for j in pr_))
                for s in ("val", "test"):
                    scores_r[sd][s][:, c] = np.maximum(scores_r[sd][s][:, c],
                                                       np.where(rule_fires(pr_, data[s][0]), p, 0.0))
        res_i = {}
        for s in ("val", "test"):
            X_, y_ = data[s][0], data[s][1] == c
            f_ = fire(R_i, X_)
            res_i[s] = {"precision": float((f_ & y_).sum() / max(f_.sum(), 1)),
                        "recall": float((f_ & y_).sum() / max(y_.sum(), 1))}
            for r, p in zip(R_i, P_i):
                scores_i[s][:, c] = np.maximum(scores_i[s][:, c], np.where(rule_fires(r, X_), p, 0.0))
        tr_ = true_rule_atoms(c, names)          # diagnosis: is the generator's rule a candidate / kept / an equivalent?
        diag = {"true_rule": None if tr_ is None else " & ".join(names[j] for j in tr_),
                "in_candidates": tr_ in set(cands), "in_kept": tr_ in set(kept),
                "in_equivalents": any(tr_ in equivalents(r, kept, F_kept, Xe) for r in R)}
        if tr_ is not None:
            f_ = rule_fires(tr_, Xe)
            diag.update(pooled_tp=int((f_ & ye).sum()), pooled_fp=int((f_ & ~ye).sum()))
        print(f"[clevr]   true rule {diag['true_rule']}: candidate {diag['in_candidates']}, kept {diag['in_kept']}, "
              f"equivalent of R {diag['in_equivalents']}, pooled TP/FP {diag.get('pooled_tp')}/{diag.get('pooled_fp')}",
              flush=True)
        rep["classes"][c]["true_rule_diag"] = diag
        rep["classes"][c]["interventions"] = {"per_rule": recs, "queries": sum(len(x["queries"]) for x in recs),
                                              "R": [x["chosen"] for x in recs], **res_i}
        nq = sum(len(x["queries"]) for x in recs)
        print(f"[clevr] class {c} + interventions: {nq} queries; equivalents per rule "
              f"{[x['equivalents'] for x in recs]} -> survivors {[x['survivors'] for x in recs]}; test P/R "
              f"{res_i['test']['precision']:.3f}/{res_i['test']['recall']:.3f}", flush=True)
        for x in recs:
            print(f"[clevr]   {x['rule']}  ->  {x['chosen']}", flush=True)
            for q in x["queries"]:
                print(f"[clevr]     query: {q['intervention']}: class kept {q['class_kept']} " + qinfo(q), flush=True)
        lines += [f"Interventions: {nq} generator queries; test P / R {res_i['test']['precision']:.3f} / "
                  f"{res_i['test']['recall']:.3f}.", ""]
        for x in recs:
            lines += [f"- `{x['rule']}`: {x['equivalents']} observationally equivalent kept rules, "
                      f"{len(x['queries'])} queries, {x['survivors']} survive -> `{x['chosen']}`"]
            lines += [f"  - query: {q['intervention']}: class kept {q['class_kept']} " + qinfo(q) for q in x["queries"]]
        lines.append("")
    acc = {}
    for s in ("val", "test"):
        y_ = data[s][1]
        pred = np.where(scores[s].max(1) > 0, scores[s].argmax(1), -1)    # no rule fires: no class (wrong)
        acc[s] = {"accuracy": float((pred == y_).mean()), "no_rule": int((scores[s].max(1) == 0).sum())}
    rep["rules_accuracy"] = acc
    lines += ["## accuracy", "", "| model | val | test |", "|---|---|---|",
              f"| rules (no interventions) | {acc['val']['accuracy']:.3f} | {acc['test']['accuracy']:.3f} |"]
    if a.interventions == "True":
        acc_i = {}
        for s in ("val", "test"):
            pred = np.where(scores_i[s].max(1) > 0, scores_i[s].argmax(1), -1)
            acc_i[s] = float((pred == data[s][1]).mean())
        rep["rules_int_accuracy"], rep["queries"] = acc_i, n_queries
        lines.append(f"| rules + {n_queries} interventions | {acc_i['val']:.3f} | {acc_i['test']:.3f} |")
        print(f"[clevr] rules + {n_queries} interventions: accuracy val {acc_i['val']:.3f}, test {acc_i['test']:.3f}",
              flush=True)
        if seeds:
            acc_r = {}
            for sd in seeds:
                acc_r[sd] = {}
                for s in ("val", "test"):
                    pred = np.where(scores_r[sd][s].max(1) > 0, scores_r[sd][s].argmax(1), -1)
                    acc_r[sd][s] = float((pred == data[s][1]).mean())
                print(f"[clevr] rules + {n_queries} random queries (seed {sd}): accuracy val {acc_r[sd]['val']:.3f}, "
                      f"test {acc_r[sd]['test']:.3f}; rules {rand_rules[sd]}", flush=True)
            acc_o = {}
            for s in ("val", "test"):
                pred = np.where(scores_o[s].max(1) > 0, scores_o[s].argmax(1), -1)
                acc_o[s] = float((pred == data[s][1]).mean())
            rep["rules_occam"] = {"accuracy": acc_o, "rules": occam_rules}
            lines.append(f"| rules + Occam, 0 queries (same hypotheses) | {acc_o['val']:.3f} | {acc_o['test']:.3f} |")
            print(f"[clevr] rules + Occam (0 queries): accuracy val {acc_o['val']:.3f}, test {acc_o['test']:.3f}; "
                  f"rules {occam_rules}", flush=True)
            mt = float(np.mean([acc_r[sd]["test"] for sd in seeds]))
            rep["rules_rand"] = {"per_seed": acc_r, "rules": rand_rules, "test_mean": mt}
            lines.append(f"| rules + {n_queries} random queries (mean of {len(seeds)} seeds) | "
                         f"{np.mean([acc_r[sd]['val'] for sd in seeds]):.3f} | {mt:.3f} |")
            print(f"[clevr] rules + random queries: test mean {mt:.3f} "
                  f"(min {min(acc_r[sd]['test'] for sd in seeds):.3f})", flush=True)
    if a.gbm == "True":
        ovr = a.gbm_ovr == "True"
        gacc, _cnt = gbm_fit_eval(data, np.zeros((0, len(names)), np.uint8), np.zeros(0, int), 1.0, ovr)
        rep["gbm_accuracy"] = gacc
        lines.append(f"| GBM (same atoms) | {gacc['val']:.3f} | {gacc['test']:.3f} |")
        print(f"[clevr] GBM accuracy val {gacc['val']:.3f}, test {gacc['test']:.3f}", flush=True)
        # the fair baseline: the GBM given the same queried interventions as labelled training images (class 3 = the
        # intervened scene is no class; predicting it counts as wrong), per sample weight
        wts = [float(x) for x in a.gbm_int_weights.split(",")]
        if INT_SAMPLES:
            Xi = np.stack([x for x, _y in INT_SAMPLES]).astype(np.uint8)
            yi = np.array([y for _x, y in INT_SAMPLES])
            rep["gbm_int"] = {}
            for wt in wts:
                ga, cnt = gbm_fit_eval(data, Xi, yi, wt, ovr)
                rep["gbm_int"][str(wt)] = dict(ga, test_pred_counts=cnt)
                lines.append(f"| GBM + the {len(Xi)} intervened images (weight {wt:g}) | {ga['val']:.3f} | "
                             f"{ga['test']:.3f} |")
                print(f"[clevr] GBM + {len(Xi)} intervened images (weight {wt:g}): accuracy val {ga['val']:.3f}, "
                      f"test {ga['test']:.3f} (their classes {np.bincount(yi, minlength=NONE_CLASS + 1).tolist()}; test predictions "
                      f"per class {cnt}, true {np.bincount(data['test'][1], minlength=NONE_CLASS + 1).tolist()})", flush=True)
        if seeds:
            rep["gbm_rand"] = {}
            for wt in wts:
                accs = []
                for sd in seeds:
                    if not rand_samples[sd]:
                        continue
                    Xr = np.stack([x for x, _y in rand_samples[sd]]).astype(np.uint8)
                    yr = np.array([y for _x, y in rand_samples[sd]])
                    ga, cnt = gbm_fit_eval(data, Xr, yr, wt, ovr)
                    accs.append(ga)
                    print(f"[clevr] GBM + {len(Xr)} random intervened images (seed {sd}, weight {wt:g}): accuracy "
                          f"val {ga['val']:.3f}, test {ga['test']:.3f} (their classes "
                          f"{np.bincount(yr, minlength=NONE_CLASS + 1).tolist()}; test predictions per class {cnt})", flush=True)
                if accs:
                    mv, mt = (float(np.mean([x[s_] for x in accs])) for s_ in ("val", "test"))
                    rep["gbm_rand"][str(wt)] = {"per_seed": accs, "val_mean": mv, "test_mean": mt}
                    lines.append(f"| GBM + random intervened images (weight {wt:g}, mean of {len(accs)} seeds) | "
                                 f"{mv:.3f} | {mt:.3f} |")
                    print(f"[clevr] GBM + random intervened images (weight {wt:g}): test mean {mt:.3f}", flush=True)
    print(f"[clevr] rules accuracy val {acc['val']['accuracy']:.3f}, test {acc['test']['accuracy']:.3f} (no rule fires: "
          f"val {acc['val']['no_rule']}, test {acc['test']['no_rule']}); {time.time() - t0:.0f} s", flush=True)
    out = Path(a.sync) / f"{time.strftime('%Y%m%d-%H%M%S')}_clevr_rules_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rules.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"[clevr] -> {out}")


if __name__ == "__main__":
    main()
