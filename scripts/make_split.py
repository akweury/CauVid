"""(2026-12-16) Video splits with another train : val : test ratio, as folds that rotate the parts, for prim_rules
--pr_split_file (rpp_heads.sh SPLIT=... SPLIT_TAG=...). ROAD++ full has 794 videos (556 / 119 / 119 so far): val and
test hold 12-27 onsets for half of the heads - the rule selection overfits val, one test onset moves recall by .04-.08.

The videos (the union of --from) are ordered by a seeded hash and cut into K = sum(ratio) equal groups; fold k:
test = groups k .. k+te-1, val = the next va groups, train = the rest (mod K). Over the K folds every video is a test
video exactly te times, so pooled test metrics cover all videos.
  python3 scripts/make_split.py --ratio 1:1:1 --out_dir /storage-01/ml-jsha/CauVid_output/roadpp/full/meta
  -> split_111_f0.json, split_111_f1.json, split_111_f2.json   ({"splits": {"train", "val", "test"}, ...})
Pure standard library (no numpy): runs on the host.
"""
import argparse
import json
import zlib
from pathlib import Path


def folds(videos, ratio, seed=0):
    """[{train, val, test}] - one split per fold (K = sum(ratio) folds of K equal hash-ordered groups)."""
    tr, va, te = ratio
    K = tr + va + te
    order = sorted(set(videos), key=lambda v: (zlib.crc32(f"{seed}:{v}".encode()), v))
    groups = [order[i * len(order) // K:(i + 1) * len(order) // K] for i in range(K)]
    out = []
    for k in range(K):
        ix = [(k + i) % K for i in range(K)]
        out.append({"test": sorted(sum((groups[g] for g in ix[:te]), [])),
                    "val": sorted(sum((groups[g] for g in ix[te:te + va]), [])),
                    "train": sorted(sum((groups[g] for g in ix[te + va:]), []))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/prim_split.json",
                    help="a split json whose videos (all parts) are re-split")
    ap.add_argument("--ratio", default="1:1:1", help="train:val:test in equal groups, e.g. 1:1:1 or 3:1:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/meta")
    a = ap.parse_args()
    ratio = [int(x) for x in a.ratio.split(":")]
    src = json.loads(Path(a.src).read_text())["splits"]
    videos = [v for part in src.values() for v in part]
    name = "".join(map(str, ratio)) + (f"s{a.seed}" if a.seed else "")
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for k, sp in enumerate(folds(videos, ratio, a.seed)):
        f = Path(a.out_dir) / f"split_{name}_f{k}.json"
        f.write_text(json.dumps({"splits": sp, "source": "make_split", "from": a.src, "ratio": a.ratio, "fold": k,
                                 "seed": a.seed}))
        print(f"{f}: train {len(sp['train'])}, val {len(sp['val'])}, test {len(sp['test'])}")


if __name__ == "__main__":
    main()
