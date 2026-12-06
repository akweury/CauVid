"""Ego heads (AV labels) with at least MIN onsets in the first 400 train videos of a SUMO dataset, AV-Brake excluded.
    python3 scripts/count_heads.py <dataset dir> <output dir of the exp> [MIN]"""
import json
import sys
from pathlib import Path

data, root = Path(sys.argv[1]), Path(sys.argv[2])
mn = int(sys.argv[3]) if len(sys.argv) > 3 else 50
lab = json.loads((data / "gt" / "label.json").read_text())["av_action_labels"]
train = json.loads((root / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]["train"]
cnt = {a: 0 for a in lab}
for v in sorted(train)[:400]:
    f = data / "gt" / f"{v}_gt.json"
    if not f.exists():
        continue
    fr = json.loads(f.read_text())["data"]["frames"]
    prev = set()
    for k in sorted(fr, key=int):
        cur = {lab[i] for i in fr[k].get("av_action_ids") or []}
        for a in cur - prev:
            cnt[a] += 1
        prev = cur
print(" ".join(a for a, n in sorted(cnt.items(), key=lambda x: -x[1]) if n >= mn and a != "AV-Brake"))
