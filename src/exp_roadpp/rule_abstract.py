"""(2026-12-22, the user: interpretability after the search) Rule abstraction by predicate invention: the finished
model's rules (the precise R + the ranked list) are rewritten into fewer rules over invented, higher-level predicates;
the search itself is unchanged (prim_rules --pr_abstract; notes_positioning sec. 22).

A predicate is a named slot = an OR over atoms. Steps, every one checked on the selection evidence (val, or train +
val pooled as R's selection: --pr_r_pool) with the alarm-episode event precision of prim_rules (event_counts):
  1. drop: a literal the rule does not need (the rule without it keeps its bar) is dropped;
  2. widen (variant predicates): a literal is replaced by the OR of every variant of its stem in the pool (the same
     primitive at other cuts / windows: acc>{0.5,1,2}@{[0-5),[5-20)}), else by its windows at its own cut;
  3. merge (synonym / disjunctive predicates): rules equal but for one slot become one rule with the OR of those
     slots (opening> | shrinks>: "receding"), repeated while rules merge;
  4. selection by description length: R' = a greedy cover of the selection onsets by the abstract rules of precision
     >= hp, the gain per cost (slots + 0.25 per atom of a predicate the model does not use yet); the list' = the other
     abstract rules by precision, each kept only if it detects a selection onset R' and the list' before it miss
     (cover) or all of them (all).
Bars: an R rule keeps hp, a list rule its own pooled precision - eps (never below the list's floor); a merged rule
the lowest bar of its members. Nothing here reads the test split."""
import re
import time
from collections import Counter, defaultdict

import numpy as np

ATOM_RE = re.compile(r"^(!?)(.*?)(?:(>=|<|>)([0-9.]+))?(?:@(\[[0-9+-]+\)))?$")


def atom_parts(name):
    m = ATOM_RE.match(name)
    return m.group(1) + m.group(2) + (m.group(3) or ""), m.group(4), m.group(5)


def stem_of(name):
    return atom_parts(name)[0]


def episodes(f, gap):
    idx = np.nonzero(f)[0]
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > gap)[0]
    return list(zip(np.r_[idx[0], idx[cut + 1]].tolist(), np.r_[idx[cut], idx[-1]].tolist()))


def event_detail(f, onsets, active, gap, lead, min_lead=0, max_early=0):
    """(true episodes, false episodes, detected onset indices) of one unit - exactly prim_rules.event_counts, with the
    detected onsets listed (the greedy cover needs which onsets, not how many)."""
    f = f & ~active
    if min_lead:
        f = f.copy()
        for o in onsets:
            f[max(0, o - min_lead):o] = False
    on = np.asarray(onsets, dtype=np.int64)
    eps = episodes(f, gap)
    tp = fp = 0
    for a, b in eps:
        m = (on >= a) & (on <= b + lead)
        if max_early:
            m &= on - a <= max_early
        if m.any():
            tp += 1
        else:
            fp += 1
    if max_early:
        det = [j for j, o in enumerate(onsets)
               if any(a < o and b >= o - lead and o - a <= max_early and f[max(a, o - lead):min(b, o - 1) + 1].any()
                      for a, b in eps)]
    else:
        det = [j for j, o in enumerate(onsets) if f[max(0, o - lead):max(0, o - min_lead)].any()]
    return tp, fp, det


class Evidence:
    """The selection units (videos / agent tracks) as packed bit columns of the pool's atoms: an OR slot = bitwise OR,
    a rule = bitwise AND of its slots; event counts only over the units a mask fires in."""

    def __init__(self, units, cols, gap, lead, min_lead=0, max_early=0, cache=400):
        """units: [(X (T, |cols|) bool - the columns of cols only, in that order -, onsets, active (T,) bool)];
        cols: the global atom indices kept (U)."""
        self.cols = np.asarray(cols, np.int64)
        self.pos = {int(c): i for i, c in enumerate(self.cols)}
        self.gap, self.lead, self.min_lead, self.max_early = gap, lead, min_lead, max_early
        lens = [len(X) for X, _o, _a in units]
        self.start = np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64) if lens else np.zeros(0, np.int64)
        self.N = int(sum(lens))
        self.unit_of = np.repeat(np.arange(len(units)), lens) if lens else np.zeros(0, np.int64)
        X = np.concatenate([X for X, _o, _a in units]) if units else np.zeros((0, len(self.cols)), bool)
        self.P = np.packbits(X, axis=0)                 # (ceil(N / 8), |U|) uint8
        self.onsets = [list(o) for _X, o, _a in units]
        self.active = [np.asarray(a, bool) for _X, _o, a in units]
        self.n_on = sum(len(o) for o in self.onsets)
        self._slot, self._rule, self.cache, self.n_eval = {}, {}, cache, 0

    def slot_bits(self, slot):
        b = self._slot.get(slot)
        if b is None:
            b = np.bitwise_or.reduce(self.P[:, [self.pos[a] for a in slot]], axis=1)
            if len(self._slot) < self.cache:
                self._slot[slot] = b
        return b

    def mask(self, slots):
        b = None
        for s in slots:
            b = self.slot_bits(s) if b is None else b & self.slot_bits(s)
        return np.unpackbits(b, count=self.N).astype(bool) if b is not None else np.ones(self.N, bool)

    def events(self, m):
        """(tp, fp, frozenset of detected (unit, onset index)) of a row mask."""
        tp = fp = 0
        det = []
        for u in np.unique(self.unit_of[np.nonzero(m)[0]]):
            s = self.start[u]
            f = m[s:s + len(self.active[u])]
            t_, f_, d_ = event_detail(f, self.onsets[u], self.active[u], self.gap, self.lead, self.min_lead,
                                      self.max_early)
            tp += t_
            fp += f_
            det += [(int(u), j) for j in d_]
        return tp, fp, frozenset(det)

    def rule(self, slots):
        """(precision, tp, fp, detected onsets) of a rule = a tuple of slots (frozensets of global atom indices)."""
        key = tuple(sorted(slots, key=lambda s: sorted(s)))
        r = self._rule.get(key)
        if r is None:
            self.n_eval += 1
            tp, fp, det = self.events(self.mask(key))
            r = self._rule[key] = (tp / max(tp + fp, 1), tp, fp, det)
        return r


def rule_key(slots):
    return tuple(sorted((frozenset(s) for s in slots), key=lambda s: sorted(s)))


def abstract(pool, names, ev, hp, eps=0.05, list_floor=0.05, min_new=1, max_r=20, list_mode="cover", lam=0.25,
             max_merge_pass=3, log=print):
    """pool: [(slots, bar, origin)] - slots a list of frozensets of global atom indices (a conjunction of ORs), bar the
    precision the rule must keep, origin "R" / "list". Returns (R' [(slots, prec)], list' [(slots, prec)], report)."""
    t0 = time.time()
    stem_atoms = defaultdict(set)
    stem_n = Counter()
    for slots, _b, _o in pool:
        for s in slots:
            for a in s:
                stem_atoms[stem_of(names[a])].add(a)
                stem_n[stem_of(names[a])] += 1

    def widenings(a):
        st, cut, _w = atom_parts(names[a])
        allv = frozenset(stem_atoms[st])
        same_cut = frozenset(v for v in allv if atom_parts(names[v])[1] == cut)
        return [w for w in (allv, same_cut) if len(w) > 1]

    # 1-2. drop + widen, per rule (R first, then the list by bar)
    out = {}                    # key -> [slots, bar, origins]
    n_drop = n_wide = 0
    for slots, bar, origin in pool:
        slots = [frozenset(s) for s in slots]
        p0 = ev.rule(rule_key(slots))[0]
        bar = min(bar, p0)                     # (a rule never has to beat its own evidence)
        if len(slots) > 1:                    # drop: the rarest stems first (context literals before core concepts)
            for s in sorted(slots, key=lambda s: max(stem_n[stem_of(names[a])] for a in s)):
                if len(slots) > 1 and s in slots:
                    rest = [x for x in slots if x != s]
                    if ev.rule(rule_key(rest))[0] >= bar:
                        slots = rest
                        n_drop += 1
        for i in sorted(range(len(slots)), key=lambda i: -max(stem_n[stem_of(names[a])] for a in slots[i])):
            if len(slots[i]) != 1:
                continue
            for w in widenings(next(iter(slots[i]))):
                cand = slots[:i] + [w] + slots[i + 1:]
                if ev.rule(rule_key(cand))[0] >= bar:
                    slots = cand
                    n_wide += 1
                    break
        k = rule_key(slots)
        if k in out:
            out[k][1] = min(out[k][1], bar)
            out[k][2].add(origin)
        else:
            out[k] = [list(k), bar, {origin}]
    n_after_widen = len(out)

    # 3. merge rules equal but for one slot
    n_merge = 0
    for _pass in range(max_merge_pass):
        groups = defaultdict(list)
        for k, (slots, _b, _o) in out.items():
            for i in range(len(slots)):
                groups[rule_key(slots[:i] + slots[i + 1:])].append((k, i))
        merged_any = False
        used = set()
        for rest, mem in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            mem = [(k, i) for k, i in mem if k in out and k not in used]
            if len(mem) < 2:
                continue
            union = frozenset().union(*[out[k][0][i] for k, i in mem])
            cand = list(rest) + [union]
            bar = min(out[k][1] for k, _i in mem)
            if ev.rule(rule_key(cand))[0] >= bar:
                ck = rule_key(cand)
                origins = set().union(*[out[k][2] for k, _i in mem])
                for k, _i in mem:
                    used.add(k)
                    out.pop(k, None)
                if ck in out:
                    out[ck][1] = min(out[ck][1], bar)
                    out[ck][2] |= origins
                else:
                    out[ck] = [list(ck), bar, origins]
                used.add(ck)
                n_merge += len(mem) - 1
                merged_any = True
        if not merged_any:
            break

    # 4. selection by description length
    rules = [(k, ev.rule(k)) for k in out]
    elig = [(k, r) for k, r in rules if r[0] >= hp]
    sel, covered, cur = [], set(), np.zeros(ev.N, bool)
    preds_used = set()

    def cost(k):
        return len(k) + lam * sum(len(s) - 1 for s in k if len(s) > 1 and s not in preds_used)
    tried = set()
    while len(sel) < max_r:
        cands = sorted(((len(r[3] - covered) / cost(k), len(r[3] - covered), r[0], i) for i, (k, r) in enumerate(elig)
                        if i not in tried and len(r[3] - covered) >= min_new), reverse=True)
        took = False
        for _g, _n, _p, i in cands[:20]:
            tried.add(i)
            k, r = elig[i]
            m = cur | ev.mask(k)
            tp, fp, det = ev.events(m)
            if tp / max(tp + fp, 1) >= hp:
                sel.append(i)
                cur, covered = m, set(det)
                preds_used.update(s for s in k if len(s) > 1)
                took = True
                break
        if not took:
            break
    R_new = [(elig[i][0], elig[i][1][0]) for i in sel]
    in_r = {elig[i][0] for i in sel}
    rest = sorted(((k, r) for k, r in rules if k not in in_r and r[0] >= list_floor), key=lambda kr: -kr[1][0])
    L_new, cov_l = [], set(covered)
    for k, r in rest:
        if list_mode == "all" or len(r[3] - cov_l) >= 1:
            L_new.append((k, r[0]))
            cov_l |= r[3]
    # the invented predicates: slots of >= 2 atoms in the final model
    pc = Counter(s for k, _p in R_new + L_new for s in k if len(s) > 1)
    rep = {"pool": len(pool), "after_widen": n_after_widen, "after_merge": len(out), "dropped_literals": n_drop,
           "widened_literals": n_wide, "merged_rules": n_merge, "R": len(R_new), "list": len(L_new),
           "R_literals": sum(len(k) for k, _p in R_new), "list_literals": sum(len(k) for k, _p in L_new),
           "predicates": len(pc), "predicate_uses": sum(pc.values()),
           "sel_onsets": ev.n_on, "R_sel_onsets": len(covered), "R_list_sel_onsets": len(cov_l),
           "evaluations": ev.n_eval, "time_s": round(time.time() - t0, 1)}
    log(f"[Abstract] pool {len(pool)} -> drop {n_drop} / widen {n_wide} literals -> {n_after_widen} rules -> merge "
        f"{n_merge} -> {len(out)}; R' {len(R_new)} ({rep['R_literals']} literals, {len(covered)}/{ev.n_on} sel onsets), "
        f"list' {len(L_new)} ({list_mode}; {len(cov_l)} onsets with R'); {len(pc)} invented predicates; "
        f"{ev.n_eval} evaluations, {rep['time_s']} s")
    return R_new, L_new, pc, rep
