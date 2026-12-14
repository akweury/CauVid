#!/usr/bin/env python3
"""(2026-12-14) Cause vs shortcut per noise level eps: does a noisier cause make the shortcut look better in the data,
and does the selected R then switch to it? Reads a conf_noise summary folder (prim_rules_<E>_n<eps>.{json,md}, copied
by scripts/conf_noise.sh) and prints a markdown table to stdout. Standard library only (runs on the host).

Table 1: every 'true' and 'shortcut' hypothesis (kinds from the --pr_audit_ref file, matched by rule text; no
selection among them) per eps: train / val precision and onset recall, ind test event P (from the ind run). Table 2
per eps: the selected R (first rule, precise mode); R's onset recall on the do-pair arms (ped1 = distractor present,
ped0 = removed; a drop means R uses the distractor); the flip test at the first budget (R + timing, GBM; val thr.).
  python3 scripts/noise_table.py <summary dir> <prefix><R> "0 0.1 0.3"
"""
import json
import os
import re
import sys


def rows_after(md, head):
    """Table rows ('| ...') of the first table after the line starting with `head`."""
    out, on, seen = [], False, False
    for ln in md.splitlines():
        if ln.startswith(head):
            on = True
            continue
        if on:
            if ln.startswith("|"):
                seen = True
                out.append([c.strip() for c in ln.strip().strip("|").split("|")])
            elif seen:
                break
    return [r for r in out if r and not set(r[0]) <= set("-")]


def pr(h, split):
    d = h.get(split) or {}
    return d.get("precision", 0.0), d.get("onsets", 0) / max(d.get("of", 0), 1)


def cell(h):
    (tp, tr), (vp, vr) = pr(h, "train"), pr(h, "val")
    t = h.get("event")
    return f"{tp:.2f} / {tr:.2f} · {vp:.2f} / {vr:.2f}" + (f" · {t[0]:.2f}" if t else "")


def load(d, exp, n):
    pj, pm = (os.path.join(d, f"prim_rules_{exp}_n{n}.{x}") for x in ("json", "md"))
    if not (os.path.isfile(pj) and os.path.isfile(pm)):
        return None, None
    J = json.load(open(pj))
    refs = {re.sub(r"\s+", "", r["rule"]): r["kind"] for r in (J.get("audit") or {}).get("refs") or []}
    J["_hyps"] = [dict(h, kind=refs.get(re.sub(r"\s+", "", h.get("rule", "")), "other"))
                  for h in J.get("hypotheses") or []]
    return J, open(pm).read()


def main(d, exp, noises):
    runs = {n: load(d, exp, n) for n in noises}
    names = []                  # hypotheses in file order, true first, then shortcut (no selection among them)
    for kind in ("true", "shortcut"):
        for n in noises:
            for h in (runs[n][0] or {}).get("_hyps", []):
                if h["kind"] == kind and (kind, h["name"]) not in names:
                    names.append((kind, h["name"]))
    L = ["## Cause vs shortcut per eps (2026-12-14; scripts/noise_table.py)", "",
         "Hypotheses of kind true / shortcut (kinds from the --pr_audit_ref file, matched by rule text), all of "
         "them, from the ind run. Cell: train P / onset recall · val P / onset recall · ind test event P. The noise "
         "is applied to train, val and test alike.", "",
         "| kind | hypothesis | " + " | ".join(f"eps {n}" for n in noises) + " |",
         "|---|---|" + "---|" * len(noises)]
    for kind, nm in names:
        cs = []
        for n in noises:
            h = [x for x in (runs[n][0] or {}).get("_hyps", []) if x["name"] == nm]
            cs.append(cell(h[0]) if h else "-")
        L.append(f"| {kind} | {nm} | " + " | ".join(cs) + " |")
    L += ["", "R: the selected rules (first one shown). Do arms: R's onset recall with / without the distractor (a "
          "drop = R uses it). Flip: event P / R / FA/min at the first budget (val thresholds).", "",
          "| eps | R | do arms R ped1 / ped0 | flip R + timing | flip GBM |", "|---|---|---|---|---|"]
    rec = lambda s: s.split("/")[1].strip() if s and s.count("/") == 2 else "-"
    for n in noises:
        J, md = runs[n]
        if J is None:
            L.append(f"| {n} | missing | | | |")
            continue
        r_ = rows_after(md, "| chosen rule (in order)")
        r_ = f"`{r_[0][0]}`" + (f" (+{len(r_) - 1})" if len(r_) > 1 else "") if r_ else "-"
        arms = {r[0]: r[3] for r in rows_after(md, "#### R and GBM on the do-pair arms") if r[0] in ("ped1", "ped0")}
        do_ = f"{rec(arms.get('ped1'))} / {rec(arms.get('ped0'))}" if arms else "-"
        fl_t = fl_g = "-"
        fm = os.path.join(d, f"prim_rules_{exp}_flip_n{n}.md")
        if os.path.isfile(fm):
            b = rows_after(open(fm).read(), "### R + timing corrector vs GBM at fixed")
            b = [r for r in b if re.match(r"^[0-9.]+$", r[0])]
            if b:
                fl_t, fl_g = b[0][1], b[0][2]
        L.append(f"| {n} | {r_} | {do_} | {fl_t} | {fl_g} |")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split())
