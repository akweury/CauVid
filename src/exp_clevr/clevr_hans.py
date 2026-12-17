"""(2026-12-17) CLEVR-Hans data reading: scene graphs -> image-level atoms for the rule learner (paper A, the
static-image experiment F2: shortcut removal vs XIL; docs/paper/notes_positioning.md sec. 11).

An image is a one-frame video: no time windows. Atoms (bool per image), all over the given scene graph:
  any:<combo>            some object has every attribute of the combo (single-object binding), combo = a non-empty
                         subset of {size, color, shape, material} values, e.g. any:large&gray&cube
  cnt:<combo>>=k         at least k objects with the combo (k = 2, 3, 5; combos of <= 2 attributes)
  left:<combo>>=k        ... of them in the left / right image half (k = 1, 2, 3; combos of <= 2 attributes)
  right:<combo>>=k
  n_obj>=k               at least k objects (k = 3 .. 10)
The class rules of the generator (CLEVR-Hans3, README of ml-research/CLEVR-Hans) answer interventions
("recolour this cube: same class?") the way re-simulation does in SUMO: gt_classes / intervene.

CLEVR-Hans7 (2026-12-17, --variant h7) adds relation atoms (single-attribute descriptors A, B; k = 1, 2):
  front:A|B>=k           an A object lies in front of >= k distinct B objects
  behind:A|B>=k          an A object lies behind >= k distinct B objects
and the 7 class rules of the README / Clevr_Hans_GTClasses_7.json. Two conventions the README leaves open - which
object of CLEVR's relationships["front"][i] is in front, and what "left half" means - are calibrated on train in
`atoms` (the setting with the best oracle agreement; written to meta.json, read by clevr_rules).

Usage (on the server; the data under /storage-01/ml-jsha/CauVid_Data/clevr_hans/CLEVR-Hans3 / CLEVR-Hans7):
  python -m src.exp_clevr.clevr_hans inspect --root <dir>            # the files and keys found (check first)
  python -m src.exp_clevr.clevr_hans atoms --root <dir> --out <dir> [--variant h7]  # atoms per split + oracle check
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

SIZES = ("large", "small")
COLORS = ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")
SHAPES = ("cube", "sphere", "cylinder")
MATERIALS = ("rubber", "metal")
SLOTS = (("size", SIZES), ("color", COLORS), ("shape", SHAPES), ("material", MATERIALS))
CNT_K = (2, 3, 5)
HALF_K = (1, 2, 3)
NOBJ_K = tuple(range(3, 11))
IMG_W = 480                         # CLEVR render width: pixel_coords[0] < IMG_W / 2 = left half
CLASS_KEYS = ("class_id", "class", "label", "class_label")
SPLITS = ("train", "val", "test")

# CLEVR-Hans3 class rules (README): each class = two objects; (confounder in train / val only)
#   1: large cube and large cylinder        (the large cube gray)
#   2: small sphere and small metal cube    (the small sphere metal)
#   3: large blue sphere and small yellow sphere
H3_RULES = {
    0: ({"size": "large", "shape": "cube"}, {"size": "large", "shape": "cylinder"}),
    1: ({"size": "small", "shape": "sphere"}, {"size": "small", "material": "metal", "shape": "cube"}),
    2: ({"size": "large", "color": "blue", "shape": "sphere"}, {"size": "small", "color": "yellow", "shape": "sphere"}),
}


# CLEVR-Hans7 class rules (README + Clevr_Hans_GTClasses_7.json; confounder in train / val only):
#   1: large cube and large cylinder                     (the large cube gray)
#   2: small sphere and small metal cube                 (the small sphere metal)
#   3: a cyan object in front of two red objects         (the cyan object a small cube)
#   4: >= 5 small objects, one green, one brown, one purple
#   5: three spheres in the left half (10 %: also three metal cylinders in the right half, in every split)
#   6: three metal cylinders in the right half (without class 5's spheres)
#   7: large blue sphere and small yellow sphere
H7_PAIRS = {0: H3_RULES[0], 1: H3_RULES[1], 6: H3_RULES[2]}
CONF = {"h3": {0: ("gray", "large", "cube"), 1: ("metal", "small", "sphere")},
        "h7": {0: ("gray", "large", "cube"), 1: ("metal", "small", "sphere"), 2: ("cube", "small", "cyan")}}   # (token, -, -): a rule literal with the token and the object

TRUE_ATOMS = {     # the class rules in atoms (diagnosis only)
    "h3": {0: ["any:large&cube", "any:large&cylinder"], 1: ["any:small&sphere", "any:small&cube&metal"],
           2: ["any:large&blue&sphere", "any:small&yellow&sphere"]},
    "h7": {0: ["any:large&cube", "any:large&cylinder"], 1: ["any:small&sphere", "any:small&cube&metal"],
           2: ["front:cyan|red>=2"], 3: ["cnt:small>=5", "any:small&green", "any:small&brown", "any:small&purple"],
           4: ["left:sphere>=3"], 5: ["right:cylinder&metal>=3"],
           6: ["any:large&blue&sphere", "any:small&yellow&sphere"]}}
REL_K = (1, 2)
CFG = {"variant": "h3", "front": "j_front_of_i", "left": "pixel"}   # set by configure() (meta.json of the atoms)
LEFT_DEFS = ("dir", "pixel", "x3<0", "x3>0", "y3<0", "y3>0")   # dir: 3d coords . the scene's directions["left"] > 0


def configure(meta):
    CFG.update({k: meta[k] for k in ("variant", "front", "left") if k in meta})


def descriptors():
    return [((s, v),) for s, vals in SLOTS for v in vals]


# ---- reading ---------------------------------------------------------------------------------------------------
def _norm(v):
    v = str(v).lower()
    return {"metallic": "metal", "rubber": "rubber", "matte": "rubber"}.get(v, v)


def find_scene_file(root, split):
    """The scene json of a split: the first *.json under <root>/<split> (or <root>) with a "scenes" list whose
    entries name the split (or whose file name does)."""
    root = Path(root)
    cands = sorted((root / split).rglob("*.json")) if (root / split).exists() else []
    cands += [p for p in sorted(root.glob("*.json")) if split in p.name.lower()]
    for p in cands:
        try:
            with open(p) as f:
                head = f.read(4096)
        except OSError:
            continue
        if '"scenes"' in head or '"objects"' in head:
            return p
    return None


def load_split(root, split):
    """[{image, objects: [{size, color, shape, material, x, z}], cls, rel}] of one split; cls: int (0-based) or None."""
    p = find_scene_file(root, split)
    if p is None:
        raise SystemExit(f"[clevr] no scene json for split {split} under {root} (run `inspect`)")
    d = json.loads(Path(p).read_text())
    scenes = d["scenes"] if isinstance(d, dict) and "scenes" in d else d
    out = []
    for sc in scenes:
        objs = []
        for o in sc.get("objects", []):
            pc = o.get("pixel_coords") or [np.nan, np.nan, np.nan]
            c3 = o.get("3d_coords") or [np.nan, np.nan, np.nan]
            objs.append({"size": _norm(o["size"]), "color": _norm(o["color"]), "shape": _norm(o["shape"]),
                         "material": _norm(o["material"]), "x": float(pc[0]), "z": float(c3[1]),
                         "x3": float(c3[0]), "y3": float(c3[1]), "id": len(objs), "_c3": [float(v) for v in c3]})
        dl = (sc.get("directions") or {}).get("left")
        for o in objs:                      # (2026-12-17) CLEVR's own left: the 3d position along the camera's left
            o["ldot"] = float(np.dot(o.pop("_c3"), dl)) if dl else np.nan
        rel = sc.get("relationships") or {}
        fr = rel.get("front") or []
        for i, o in enumerate(objs):        # (2026-12-17) both readings of relationships["front"]; ids survive removal
            o["fr_j"] = {int(j) for j in (fr[i] if i < len(fr) else [])}          # j in front of i
            o["fr_i"] = {j for j in range(len(objs)) if j < len(fr) and i in fr[j]}  # i in front of j
        cls = next((sc[k] for k in CLASS_KEYS if k in sc), None)
        out.append({"image": sc.get("image_filename", sc.get("image_index")), "objects": objs,
                    "cls": None if cls is None else int(cls), "rel": rel})
    return out, p


# ---- atoms -----------------------------------------------------------------------------------------------------
def combos(max_attrs=4):
    """Every attribute combo of 1..max_attrs slots: [((slot, value), ...)]."""
    out = []
    for r in range(1, max_attrs + 1):
        for slots in itertools.combinations(SLOTS, r):
            for vals in itertools.product(*[v for _s, v in slots]):
                out.append(tuple((s, v) for (s, _vs), v in zip(slots, vals)))
    return out


def combo_name(c):
    order = {s: i for i, (s, _v) in enumerate(SLOTS)}
    return "&".join(v for _s, v in sorted(c, key=lambda sv: order[sv[0]]))


def atom_names():
    names = [f"any:{combo_name(c)}" for c in combos(4)]
    c2 = combos(2)
    names += [f"cnt:{combo_name(c)}>={k}" for c in c2 for k in CNT_K]
    names += [f"{h}:{combo_name(c)}>={k}" for h in ("left", "right") for c in c2 for k in HALF_K]
    names += [f"n_obj>={k}" for k in NOBJ_K]
    if CFG["variant"] == "h7":
        D = descriptors()
        names += [f"{r}:{combo_name(a)}|{combo_name(b)}>={k}" for r in ("front", "behind") for a in D for b in D
                  for k in REL_K]
    return names


def front_matrix(objs, front=None):
    """M[a, b]: object a lies in front of object b (CLEVR relationships, the calibrated reading; ids survive edits)."""
    front = front or CFG["front"]
    ids = [o["id"] for o in objs]
    M = np.zeros((len(objs), len(objs)), bool)
    for b, ob in enumerate(objs):
        for a, oa in enumerate(objs):
            if a != b:
                M[a, b] = (oa["id"] in ob["fr_j"]) if front == "j_front_of_i" else (ob["id"] in oa["fr_j"])
    del ids
    return M


def left_mask(objs, left=None):
    left = left or CFG["left"]
    if not objs:
        return np.zeros(0, bool)
    if left == "pixel":
        return np.array([o["x"] < IMG_W / 2 for o in objs], bool)
    if left == "dir":
        return np.array([o.get("ldot", np.nan) > 0 for o in objs], bool)
    k, sgn = left[:2], left[2]
    return np.array([(o[k] < 0) if sgn == "<" else (o[k] > 0) for o in objs], bool)


def _match(objs, c):
    return np.array([all(o[s] == v for s, v in c) for o in objs], bool) if objs else np.zeros(0, bool)


def scene_atoms(objs):
    """(len(atom_names()),) bool of one scene."""
    left = left_mask(objs)
    row = [bool(_match(objs, c).any()) for c in combos(4)]
    for c in combos(2):
        n = int(_match(objs, c).sum())
        row += [n >= k for k in CNT_K]
    for half in (left, ~left):
        for c in combos(2):
            n = int((_match(objs, c) & half).sum())
            row += [n >= k for k in HALF_K]
    row += [len(objs) >= k for k in NOBJ_K]
    if CFG["variant"] == "h7":
        M = front_matrix(objs)
        Dm = [_match(objs, d) for d in descriptors()]
        for MM in (M, M.T):                 # front: a in front of b; behind: a behind b
            for ma in Dm:
                for mb in Dm:
                    n = (MM & mb[None, :]).sum(1) if len(objs) else np.zeros(0, int)
                    row += [bool((ma & (n >= k)).any()) for k in REL_K]
    return np.array(row, bool)


def split_atoms(scenes):
    X = np.stack([scene_atoms(s["objects"]) for s in scenes]) if scenes else np.zeros((0, len(atom_names())), bool)
    y = np.array([-1 if s["cls"] is None else s["cls"] for s in scenes], np.int64)
    return X, y


# ---- the generator's class rules (the intervention oracle) -----------------------------------------------------
def _pair(objs, a, b):
    ma, mb = _match(objs, tuple(a.items())), _match(objs, tuple(b.items()))
    return any(ma[i] and mb[j] and i != j for i in range(len(objs)) for j in range(len(objs)))


def gt_classes(objs, rules=None, front=None, left=None):
    """The classes whose rule holds in the scene. H3: two distinct objects with the two attribute sets. H7: the 7
    README rules (class 6 only without class 5's three left spheres: class rule 5b contains it)."""
    if CFG["variant"] != "h7" or rules is not None:
        return sorted(k for k, (a, b) in (rules or H3_RULES).items() if _pair(objs, a, b))
    out = [k for k, (a, b) in H7_PAIRS.items() if _pair(objs, a, b)]
    if objs:
        M = front_matrix(objs, front)
        cy, rd = _match(objs, (("color", "cyan"),)), _match(objs, (("color", "red"),))
        if (cy & ((M & rd[None, :]).sum(1) >= 2)).any():
            out.append(2)
        sm = _match(objs, (("size", "small"),))
        if sm.sum() >= 5 and all((sm & _match(objs, (("color", c_),))).any() for c_ in ("green", "brown", "purple")):
            out.append(3)
        lm = left_mask(objs, left)
        sph = int((_match(objs, (("shape", "sphere"),)) & lm).sum()) >= 3
        cyl = int((_match(objs, (("shape", "cylinder"), ("material", "metal"))) & ~lm).sum()) >= 3
        if sph:
            out.append(4)
        elif cyl:
            out.append(5)
    return sorted(out)


def intervene(objs, i, remove=False, **attrs):
    """A copy of the scene with object i removed or its attributes set (e.g. color="red")."""
    new = [dict(o) for o in objs]
    if remove:
        del new[i]
    else:
        new[i].update({k: _norm(v) for k, v in attrs.items()})
    return new


# ---- commands --------------------------------------------------------------------------------------------------
def cmd_inspect(a):
    root = Path(a.root)
    print(f"[clevr] root {root}: " + ", ".join(sorted(p.name for p in root.iterdir())[:20]))
    for split in SPLITS:
        p = find_scene_file(root, split)
        imgs = list((root / split).rglob("*.png"))[:3] if (root / split).exists() else []
        print(f"[clevr] {split}: scene file {p}; {len(list((root / split).rglob('*.png'))) if imgs else 0} png, "
              f"e.g. {[i.name for i in imgs]}")
        if p is None:
            continue
        d = json.loads(p.read_text())
        scenes = d["scenes"] if isinstance(d, dict) and "scenes" in d else d
        print(f"[clevr]   top-level keys {list(d.keys()) if isinstance(d, dict) else type(d).__name__}; "
              f"{len(scenes)} scenes; scene keys {sorted(scenes[0].keys())}")
        print(f"[clevr]   object keys {sorted(scenes[0]['objects'][0].keys())}; first object "
              f"{ {k: scenes[0]['objects'][0][k] for k in ('size', 'color', 'shape', 'material') if k in scenes[0]['objects'][0]} }")
        ck = [k for k in CLASS_KEYS if k in scenes[0]]
        print(f"[clevr]   class key {ck or 'NOT FOUND'}"
              + (f"; values {sorted({s[ck[0]] for s in scenes})}" if ck else ""))


def calibrate(scenes):
    """(H7) the reading of relationships["front"] and of "left half" with the best train oracle agreement."""
    y = [s["cls"] for s in scenes]
    res = {}
    for fr in ("j_front_of_i", "i_front_of_j"):
        for lf in LEFT_DEFS:
            res[(fr, lf)] = sum(gt_classes(s["objects"], front=fr, left=lf) == [c] for s, c in zip(scenes, y))
    for (fr, lf), n in sorted(res.items(), key=lambda kv: -kv[1]):
        print(f"[clevr] calibration: front {fr}, left {lf}: oracle agrees {n}/{len(scenes)}", flush=True)
    return max(res, key=res.get), {f"{fr}|{lf}": n for (fr, lf), n in res.items()}


def cmd_atoms(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    CFG["variant"] = a.variant
    cal = None
    if a.variant == "h7":
        (CFG["front"], CFG["left"]), cal = calibrate(load_split(a.root, "train")[0])
    names = atom_names()
    rep = {"root": str(a.root), "n_atoms": len(names), "splits": {}, "variant": a.variant, "front": CFG["front"],
           "left": CFG["left"], "calibration": cal}
    (out / "meta.json").write_text(json.dumps({k: rep[k] for k in ("root", "variant", "front", "left")}))
    for split in SPLITS:
        scenes, p = load_split(a.root, split)
        X, y = split_atoms(scenes)
        np.savez_compressed(out / f"{split}_atoms.npz", X=np.packbits(X, axis=1), n_atoms=X.shape[1], y=y,
                            images=np.array([str(s["image"]) for s in scenes]))
        # the oracle check: the generator's rules reproduce the labels (only one class rule should hold)
        gt = [gt_classes(s["objects"]) for s in scenes]
        agree = sum(g == [c] for g, c in zip(gt, y))
        per_cls = {int(c): round(sum(g == [c] for g, c_ in zip(gt, y) if c_ == c) / max(int((y == c).sum()), 1), 3)
                   for c in np.unique(y)}
        print(f"[clevr] {split}: oracle agreement per class {per_cls}", flush=True)
        from collections import Counter
        bad = Counter((int(c), tuple(g)) for g, c in zip(gt, y) if g != [c])
        print(f"[clevr] {split}: disagreements (label, classes whose rule holds): {bad.most_common(12)}", flush=True)
        multi = sum(len(g) > 1 for g in gt)
        none = sum(len(g) == 0 for g in gt)
        conf = {}                    # the confounders: how often the class-1 large cube is gray, the class-2 sphere metal
        cc = {"class1 large cube gray": (0, "color", "gray", {"size": "large", "shape": "cube"}),
              "class2 small sphere metal": (1, "material", "metal", {"size": "small", "shape": "sphere"})}
        if a.variant == "h7":
            cc["class3 cyan object small cube"] = (2, "shape", "cube", {"color": "cyan"})
        for k, (cls, attr, val, cond) in cc.items():
            objs = [o for s in scenes if s["cls"] == cls for o in s["objects"]
                    if all(o[s_] == v_ for s_, v_ in cond.items())]
            conf[k] = round(sum(o[attr] == val for o in objs) / max(len(objs), 1), 3)
        rep["splits"][split] = {"file": str(p), "images": len(scenes), "classes": np.bincount(y[y >= 0]).tolist(),
                                "oracle_agree": round(agree / max(len(scenes), 1), 4), "oracle_multi": multi,
                                "oracle_none": none, "confounders": conf}
        print(f"[clevr] {split}: {len(scenes)} images, classes {rep['splits'][split]['classes']}, {X.shape[1]} atoms "
              f"({X.mean():.3f} on); oracle agrees {agree}/{len(scenes)} (several classes {multi}, none {none}); "
              f"confounders {conf}", flush=True)
    (out / "atom_names.json").write_text(json.dumps(names))
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"[clevr] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "atoms"])
    ap.add_argument("--root", default="/storage-01/ml-jsha/CauVid_Data/clevr_hans/CLEVR-Hans3")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_output/clevr_hans3/atoms")
    ap.add_argument("--variant", default="h3", choices=["h3", "h7"])
    a = ap.parse_args()
    {"inspect": cmd_inspect, "atoms": cmd_atoms}[a.cmd](a)


if __name__ == "__main__":
    main()
