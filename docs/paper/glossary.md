# Glossary: names in the paper vs the code

Agreed with the user on 2026-12-10.
- **Paper terms:** representative, atom family, agent class, coverage cluster. Use the paper names in the paper
  and in the `notes_*.md` files.
- **Code:** keeps its current names (seed, stem, group, ...).

## Rule language

| Chinese | paper | code | meaning |
|---|---|---|---|
| 原语 | primitive | primitive | a designed basic measurement (distance, TTC, ...) |
| 原子 | atom | atom | a primitive with a cut and a time window, true / false (`ped.any:hw<6.3@[0-20)`) |
| 原子族 | **atom family** | stem | an atom without its cut and window (`ped.any:hw<`) |
| 对象类 | **agent class** | group | the class an atom describes: ped, veh, cyc, tl (bk and ego are no agents) |
| 条件 | literal | literal | an atom or its negation in a rule |
| 规则 | (conjunctive) rule | rule | a conjunction of literals |
| 细化 | refinement | child | a rule with one more literal |

## Search (step 1: the pool must contain the true rule)

| Chinese | paper | code | meaning |
|---|---|---|---|
| 父节点 / 子节点 | parent / child (refinement) | beam parent / child | a beam rule and its refinements |
| 名额 | slot | `--pr_children` | children a parent passes to the next level |
| 严格支配 | strict dominance | `--pr_child_dom_mode strict` | another child covers at least the same positives with at most the same false positives |
| 簇 | **coverage cluster** | (child) cluster, `cluster_rules` | precise children whose covered onsets lie mostly inside the widest one's |
| 代表 | **representative** | seed | the widest rule of a coverage cluster |
| 代表名额 | representative slots | `--pr_child_seeds` | one reserved slot per coverage cluster |
| 挤占 | crowding-out | - | many narrow precise variants fill the slots, and the wide true rule drops out |

## Pool and observational elimination (step 2)

| Chinese | paper | code | meaning |
|---|---|---|---|
| 候选池 | candidate pool | candidates | all rules the search generates |
| 保留池 | kept pool | kept | rules that pass the val keep test |
| 近似副本剪枝 | near-duplicate pruning | near copy | drop the lower-ranked rule at Jaccard >= 0.8 |
| 竞争组 | competing group | group (audit) | kept rules clustered by coverage: competing explanations of the same onsets |
| Rashomon 集 | Rashomon set | rashomon | the rules of a group that cannot be told apart from its best one |
| 分歧诊断 | disagreement analysis | disagreement diagnosis | compare two rules where only one of them alarms |
| 单独报警 | exclusive alarms | A only / B only | events where only one of the two rules alarms |

Verdicts of the disagreement analysis:

| code | Chinese | paper | action |
|---|---|---|---|
| 1 | 分不开 | indistinguishable | intervene |
| 1b | 嵌套 | nested | intervene |
| 2 | 被否定 | refuted | eliminate observationally |
| 3 | 互补（殊途同归） | complementary | keep both |
| 4 | 不稳定 | unstable | intervene |
| 5 | 依赖共现 | co-occurrence-dependent | intervene |
| 0 | 都不成立 | neither | no decision |
| R | 细化 | refinement | not competing |
| - | 同义 | synonyms | merge |

## Interventions (step 3)

| Chinese | paper | code | meaning |
|---|---|---|---|
| 干预对 | do-pair | pair | the same seed simulated with and without the distractor |
| 臂 | arm | `__ped1` / `__ped0` | one video of a do-pair |
| 实体干预 | entity intervention | `--pr_int_mode entity` | which atoms describe the entity, then whether it is a cause |
| 描述原子 | description atoms | described | atoms that change when the entity's boxes are deleted |
| 有效对 | informative pair | informative pairs | a do-pair with an onset of the head in an arm |
| 非原因判定 | no-effect verdict | no_cause | enough informative pairs, and no brake changed |
| 封禁范围 | ban scope: atom / atom family / agent class | `--pr_int_ban_scope` atom / stem / group | what is banned after a no-effect verdict |
| 干预预算 | intervention budget k | `--pr_int_k` | do-pairs used |

## Benchmark and evaluation

| Chinese | paper | meaning |
|---|---|---|
| 原因 / 捷径 / 干扰物 | cause / shortcut / distractor | a shortcut is a rule that uses the distractor |
| 混杂强度 ρ | confounding strength ρ | P(distractor \| cause) in training |
| 感知噪声 ε | perception noise ε | per video, the junction control is perceived wrong with probability ε |
| 独立 / 翻转测试 | independent / flipped test | distractor independent of the cause / correlation reversed |
| 规则集 R | rule set R | the final rules |
| 精度优先规则集 | precision-first R | `--pr_r_mode precise` |
| 时间校正器 T | timing corrector T | R + T is the main method |
| 误报预算 | FA budget (FA/min) | false alarms per minute; thresholds chosen on val |
