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

Usage (on the server; the data under /storage-01/ml-jsha/CauVid_Data/clevr_hans/CLEVR-Hans3):
  python -m src.exp_clevr.clevr_hans inspect --root <dir>            # the files and keys found (check first)
  python -m src.exp_clevr.clevr_hans atoms --root <dir> --out <dir>  # atoms per split + the oracle check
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
                         "material": _norm(o["material"]), "x": float(pc[0]), "z": float(c3[1])})
        cls = next((sc[k] for k in CLASS_KEYS if k in sc), None)
        out.append({"image": sc.get("image_filename", sc.get("image_index")), "objects": objs,
                    "cls": None if cls is None else int(cls), "rel": sc.get("relationships")})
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
    return names


def _match(objs, c):
    return np.array([all(o[s] == v for s, v in c) for o in objs], bool) if objs else np.zeros(0, bool)


def scene_atoms(objs):
    """(len(atom_names()),) bool of one scene."""
    left = np.array([o["x"] < IMG_W / 2 for o in objs], bool) if objs else np.zeros(0, bool)
    row = [bool(_match(objs, c).any()) for c in combos(4)]
    for c in combos(2):
        n = int(_match(objs, c).sum())
        row += [n >= k for k in CNT_K]
    for half in (left, ~left):
        for c in combos(2):
            n = int((_match(objs, c) & half).sum())
            row += [n >= k for k in HALF_K]
    row += [len(objs) >= k for k in NOBJ_K]
    return np.array(row, bool)


def split_atoms(scenes):
    X = np.stack([scene_atoms(s["objects"]) for s in scenes]) if scenes else np.zeros((0, len(atom_names())), bool)
    y = np.array([-1 if s["cls"] is None else s["cls"] for s in scenes], np.int64)
    return X, y


# ---- the generator's class rules (the intervention oracle) -----------------------------------------------------
def gt_classes(objs, rules=H3_RULES):
    """The classes whose rule holds in the scene: two distinct objects with the two attribute sets."""
    out = []
    for k, (a, b) in rules.items():
        ma, mb = _match(objs, tuple(a.items())), _match(objs, tuple(b.items()))
        if any(ma[i] and mb[j] and i != j for i in range(len(objs)) for j in range(len(objs))):
            out.append(k)
    return out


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


def cmd_atoms(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = atom_names()
    rep = {"root": str(a.root), "n_atoms": len(names), "splits": {}}
    for split in SPLITS:
        scenes, p = load_split(a.root, split)
        X, y = split_atoms(scenes)
        np.savez_compressed(out / f"{split}_atoms.npz", X=np.packbits(X, axis=1), n_atoms=X.shape[1], y=y,
                            images=np.array([str(s["image"]) for s in scenes]))
        # the oracle check: the generator's rules reproduce the labels (only one class rule should hold)
        gt = [gt_classes(s["objects"]) for s in scenes]
        agree = sum(g == [c] for g, c in zip(gt, y))
        multi = sum(len(g) > 1 for g in gt)
        none = sum(len(g) == 0 for g in gt)
        conf = {}                    # the confounders: how often the class-1 large cube is gray, the class-2 sphere metal
        for k, (attr, val, cond) in {"class1 large cube gray": ("color", "gray", {"size": "large", "shape": "cube"}),
                                     "class2 small sphere metal": ("material", "metal",
                                                                   {"size": "small", "shape": "sphere"})}.items():
            cls = 0 if k.startswith("class1") else 1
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
    a = ap.parse_args()
    {"inspect": cmd_inspect, "atoms": cmd_atoms}[a.cmd](a)


if __name__ == "__main__":
    main()
