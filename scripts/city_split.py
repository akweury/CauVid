"""(2026-12-15) City splits of ROAD++ (ROAD-Waymo) for a natural distribution shift: train in one city, test in the
other (Waymo v2 stats: location_sf 409, location_phx 284, location_other 105 segments).

Per source city A (sf, phx) the videos of A are split by a hash of the video id into train 70 / val 15 / test 15; two
split files share train and val:
  city_<a>_in.json   test = the held-out videos of A          (in-distribution)
  city_<a>2<b>.json  test = all videos of the other city B    (shift)
Videos: matched to their Waymo segment (scripts/waymo_match.py, rate >= --min_rate); the others are dropped.
Use: prim_rules --pr_split_file <out>/city_sf2phx.json (and city_sf_in.json for the in-distribution reference).

  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    bash -c "pip install -q pyarrow==17.0.0 && python scripts/city_split.py"
"""
import argparse
import json
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/waymo_match.json")
    ap.add_argument("--stats", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/training/stats")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_Data/roadpp/city_splits")
    ap.add_argument("--min_rate", type=float, default=0.5)
    ap.add_argument("--env_out", default="/storage-01/ml-jsha/CauVid_Data/roadpp/city_splits/video_env.json",
                    help="(2026-12-17) {videos: {video: {city, tod}}} for prim_rules --pr_env_map (invariance test)")
    a = ap.parse_args()

    match = json.loads(Path(a.match).read_text())
    loc, tod = {}, {}
    for f in sorted(Path(a.stats).glob("*.parquet")):
        d = pd.read_parquet(f)
        loc[f.stem] = str(d["[StatsComponent].location"].iloc[0]).replace("location_", "")
        tod[f.stem] = str(d["[StatsComponent].time_of_day"].iloc[0])
    city = {}
    for v, r in match.items():
        if r.get("segment") and r.get("rate", 0) >= a.min_rate and r["segment"] in loc:
            city[v] = loc[r["segment"]]
    print(f"[city] {len(city)} of {len(match)} videos matched; by city {dict(Counter(city.values()))}; "
          f"by time of day {dict(Counter(tod[match[v]['segment']] for v in city))}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.env_out:
        ve = {v: {"city": c, "tod": tod[match[v]["segment"]]} for v, c in sorted(city.items())}
        Path(a.env_out).write_text(json.dumps({"videos": ve, "source": "waymo v2 stats"}, indent=1))
        print(f"[city] {a.env_out}: {len(ve)} videos")
    for src, dst in (("sf", "phx"), ("phx", "sf")):
        vs = sorted(v for v, c in city.items() if c == src)
        part = {"train": [], "val": [], "test": []}
        for v in vs:
            h = zlib.crc32(v.encode()) % 100
            part["train" if h < 70 else "val" if h < 85 else "test"].append(v)
        other = sorted(v for v, c in city.items() if c == dst)
        for name, test, note in ((f"city_{src}_in", part["test"], f"train / val / test all {src} (hash 70/15/15)"),
                                 (f"city_{src}2{dst}", other, f"train / val {src}, test all {dst}")):
            sp = {"train": part["train"], "val": part["val"], "test": test}
            (out / f"{name}.json").write_text(json.dumps({"splits": sp, "source": "city", "note": note}, indent=1))
            print(f"[city] {out / name}.json: " + ", ".join(f"{k} {len(x)}" for k, x in sp.items()) + f" ({note})")


if __name__ == "__main__":
    main()
