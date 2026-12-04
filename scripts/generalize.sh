#!/bin/bash
# Rule generalization on the onset runs of L0s and L1 (2026-12-04): a layer over the sparse AV-Brake rules
# (`generalize.py`): per literal, left / right siblings (symmetric, complementary, one-sided), the age profile over
# the duration bins (one range or several) and substitutes; the generalized rules selected again and tested.
# Question: does R1 collapse to 1-2 rules ("ego moving & a pedestrian began crossing < 2 s ago"), R3 likewise, at
# the same test precision, and do the age ranges match the injected lags (R1 1-2 s, R3 0.5-1.5 s)?
# Needs the onset_dur.sh outputs (rules *_l0sdur / *_l1dur and their sparse runs). gallus:
#   screen -dmS gen bash -c "bash scripts/generalize.sh 1 3; exec bash"   (v3 since 2026-12-04 evening)
# Logs: logs/gen_<ds>.log; summary: sumo_ped_l1/sync/<time>_generalize_onset_v3/ (sync_results.sh -e sumo_ped_l1).
GA=${1:-1}; GB=${2:-3}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
DUR="--durations True --duration_labels Brake,Stop,MovAway,Xing,XingFmLft,XingFmRht,Wait2X,Red,Amber"
mkdir -p logs

one() {     # one <ds label> <exp> <gpu>
  local ds=$1 exp=$2 gpu=$3
  echo "[gen] $ds ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" --generalize -- --exp "$exp" --machine dgx-jing --shape_phases True \
      --num_epochs 100 --run_id "20261204-${ds}dur_lab" $DUR --lab_former factor --gen_rules "*_${ds}dur" \
      > "logs/gen_${ds}.log" 2>&1 || echo "[gen] $ds FAILED, see logs/gen_${ds}.log"
}

one l0s sumo_ped_l0s "$GA" &
one l1 sumo_ped_l1 "$GB" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_generalize_onset_v3
mkdir -p "$OUT"
{
  echo "# Rule generalization v3 of the onset sparse rules (L0s, L1): every change kept only if the Wilson lower bound over onsets does not fall"
  for ds in l0s l1; do
    f=$(grep -o "\[Gen\] \S*generalize.md" "logs/gen_${ds}.log" | tail -1 | sed 's/\[Gen\] //')
    echo; echo "## $ds"; echo
    if [ -n "$f" ] && [ -f "$f" ]; then
      cp "$f" "$OUT/generalize_${ds}.md"
      sed -n '/^| head/,/^$/p' "$f"
      sed -n '/^### Selected generalized rules/,/^### Per sparse rule/p' "$f" | grep "^|"
    else
      echo "missing (logs/gen_${ds}.log)"; tail -n 5 "logs/gen_${ds}.log"
    fi
  done
  echo
  echo "Base (onset sparse): L0s 9 rules, test P 0.848, R 0.554; L1 11 rules, test P 0.869, R 0.517."
  echo "v1 (13:22): L0s 9 -> 5 rules, test P 0.873, R 0.558; L1 11 -> 8 rules, test P 0.810, R 0.570 (unrelated substitutes merged)."
  echo "v2 (14:45): L0s 9 -> 5 rules, test P 0.894, R 0.528 (R1 still 3 rules); L1 11 -> 9 rules, test P 0.824, R 0.560 (widened ranges on few onsets)."
  echo "Injected: R1 brake 1-2 s (10-20 frames) after a crossing starts, ego >= 1.5 m/s; R3 0.5-1.5 s (5-15 frames)."
  echo "Per-literal details (siblings, age bins, segments, substitutes): generalize_<ds>.md"
} | tee "$OUT/summary.md"
echo "[gen] all done ($(date '+%F %T')); summary: $OUT/summary.md"
