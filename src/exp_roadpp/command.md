
./run_roadpp_docker.sh --gpu 4 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --mode list --root "av:AV-Mov(own)@1" --hit_slots 2
./run_roadpp_docker.sh --gpu 1 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --root "av:AV-Mov(own)@1 & veh:Brake(ahead)@1 & !veh:Stop(ahead)@1" --hit_slots 2 --invert --mode tree

./run_roadpp_docker.sh --gpu 1 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --root 'av:AV-Mov(own)@1 & veh:Brake(ahead)@1 & !veh:Stop(ahead)@1' --hit_slots 2 --invert --mode list


./run_roadpp_docker.sh --gpu 2 --residual_clips -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --rule_list /storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v7/rule_tree/av_AV-Brake__av_AV_Mov_own_1_rahead_w2_list.json
./run_roadpp_docker.sh --gpu 2 --residual_clips -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --rule_list /storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v7/rule_tree/av_AV-Brake__av_AV_Mov_own_1_rahead_w2_list.json

./run_roadpp_docker.sh --gpu 7 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --mode list --root 'av:AV-Mov(own)@1' --hit_slots 2
./run_roadpp_docker.sh --gpu 7 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --mode list --root 'av:AV-Mov(own)@1' --hit_slots 2
./run_roadpp_docker.sh --gpu 7 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --head av:AV-Stop --mode list --root 'av:AV-Mov(own)@1' --hit_slots 2

./run_roadpp_docker.sh --gpu 7 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --mode tree --root 'av:AV-Mov(own)@1 & av:tl_grow(own)@1' --hit_slots 2 --max_depth 3
./run_roadpp_docker.sh --gpu 7 --rule_tree -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --mode list --root 'av:AV-Mov(own)@1' --hit_slots 2 --min_prec 0.25
./run_roadpp_docker.sh --gpu 7 --residual_clips -- --exp sumo_maps_v7 --machine dgx-jing --roles ahead --ego_motion True --rule_list /storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v7/rule_tree/av_AV-Brake__av_AV_Mov_own_1_rahead_w2_egov3_list.json --no_render

./run_roadpp_docker.sh --gpu 6 -- --exp sumo_maps_v7 --machine dgx-jing --num_epochs 50
./run_roadpp_docker.sh --gpu 6 -- --exp sumo_maps_v7 --machine dgx-jing --num_epochs 50 --run_id 20261120-132819_dgx-jing_a4e02b
./run_roadpp_docker.sh --gpu 4 -- --exp sumo_maps_v7 --machine dgx-jing --num_epochs 200
./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-shape2_lab --lab_variants relaxed_nn_ns,relaxed_nn,relaxed+precise_nn_ns,relaxed+precise_nn



./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True \
    --run_id 20261123-shape4_lab \
    --lab_variants relaxed+precise_nn_nd_np,relaxed+precise_nn_nd,relaxed+precise_nn_np,relaxed+precise_nn

./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt7_lab --lab_mlp False --lab_fast True --lab_mdl 0.03,0.1 --lab_variants relaxed_nn_ng,relaxed_nn


### 跨类别共享模式
如果某条规则在某一个类别成立，那么测试其在其他类别上的适用性，如果适用率较高，则生成新的跨类别规则，无需从头重新挖掘规则。


### 运动轨迹RAW模式
对于同一个行为的运动轨迹，RAW模式记录每一帧的原始位置信息，而不进行任何离散化或特征提取。
将RAW格式的轨迹进行符号化处理，是否可以通过数学公式拟合？ 学出一个可以安全描述的运动范围？


./run_roadpp_docker.sh --gpu 6 --atom_probe -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt7_lab --probe_head Car:Jun


./run_roadpp_docker.sh --gpu 6 --atom_probe -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt7_lab --probe_head Car:Jun --probe_skip_rules True

./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_prepare_only True

./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_prepare_only True --lab_mlp False


./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_mlp False --lab_variants relaxed_nn_ng --lab_root_exclude shape,gestalt 2>&1 | tee rule_lab_gst8_gpu2.log

./run_roadpp_docker.sh --gpu 1 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_mlp False --lab_variants relaxed_nn --lab_root_exclude shape,gestalt 2>&1 | tee rule_lab_gst8_gpu3.log


./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_mlp False --lab_variants relaxed_nn --lab_root_exclude shape 2>&1 | tee rule_lab_gst8_gpu4.log

./run_roadpp_docker.sh --gpu 5 --atom_probe -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --probe_head Car:Jun --probe_target eventual --probe_rules "Car:IncomLane(own)@1;Car:IncomLane(own)@1 & TL:Red(other)@1;Car:IncomLane(own)@1 & TL:Green(other)@1;Car:IncomLane(own)@1 & !Car:Jun(own)@1 & !Car:Jun(own)@2 & !Car:Jun(own)@3"

./run_roadpp_docker.sh --gpu 5 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --gestalt True --run_id 20261123-gestalt8_lab --lab_target eventual --lab_heads Car:Jun --lab_variants relaxed_nn_ng --lab_root_exclude shape,gestalt


./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egoturn_lab --lab_prepare_only True --lab_mlp False

./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egoturn_lab --lab_mlp False --lab_fast True --lab_variants relaxed_nn --lab_forbid av:turn_ 2>&1 | tee rule_lab_egoturn_A.log

./run_roadpp_docker.sh --gpu 5 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egoturn_lab --lab_mlp False --lab_fast True --lab_variants relaxed_nn 2>&1 | tee rule_lab_egoturn_B.log


./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_variants relaxed_nn,exh_nn,relaxed+exh_nn --lab_check True --lab_merge True --lab_forbid av:lay_ 2>&1 | tee rule_lab_cv_mg_A.log


./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_variants relaxed_nn,exh_nn,relaxed+exh_nn --lab_check True 2>&1 | tee rule_lab_cv.log

./run_roadpp_docker.sh --gpu 7 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_variants relaxed_nn,exh_nn,relaxed+exh_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_cv_mg.log



./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+exh_nn,relaxed+exh+tr_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_quick_tr.log

./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+tr_nn,tr_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_quick_tr2.log

./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+tr_nn,relaxed+trp_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_quick_trp.log

./run_roadpp_docker.sh --gpu 5 --head_clips -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --clip_heads Bus:MovRht --clip_variant relaxed+tr

./run_roadpp_docker.sh --gpu 4 --head_clips -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --clip_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --clip_variant relaxed+tr --clip_videos val --num 1000


./run_roadpp_docker.sh --gpu 5 --compare_clips -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --clip_heads Cyc:VehLane,Cyc:MovAway,Bus:MovRht,Mobike:TurRht,Bus:VehLane

./run_roadpp_docker.sh --gpu 4 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+tr_nn,relaxed+trp_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_quick_mirror.log


./run_roadpp_docker.sh --gpu 5 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+tr_nn,relaxed+trp_nn --lab_check True --lab_merge True --lab_tr_mirror False 2>&1 | tee rule_lab_quick_nomirror.log

./run_roadpp_docker.sh --gpu 5 --rule_lab -- --exp sumo_maps_v7 --machine dgx-jing --shape_phases True --run_id 20261123-egolay_lab --lab_mlp False --lab_fast True --lab_heads Bus:VehLane,Bus:MovRht,Cyc:VehLane,Mobike:TurRht,MedVeh:HazLit,Mobike:Brake,Cyc:MovAway,Mobike:Jun --lab_variants relaxed_nn,relaxed+tr_nn,relaxed+trp_nn --lab_check True --lab_merge True 2>&1 | tee rule_lab_quick_mirror2.log

./run_roadpp_docker.sh --gpu 7 -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --dataset_only True 2>&1 | tee v8_dataset.log

./run_roadpp_docker.sh --gpu 7 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_prepare_only True --lab_eval_split valtest 2>&1 | tee v8_prepare.log



./run_roadpp_docker.sh --gpu 2 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_prepare_only True --lab_eval_split valtest 2>&1 | tee v8_prepare.log

screen -dmS lamsel bash -c "./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_merge True --lab_exh_gain 1.5 --lab_mdl s0.1,s0.03 --lab_select True --lab_select_scorer mdls_0.1,mdls_0.03,soft_logit --lab_select_min_pos 100 --lab_eval_split valtest --lab_tag lamsel --lab_heads Bus:OutgoLane,Cyc:OutgoLane,Bus:IncomLane,Car:Brake,Car:IncomLane 2>&1 | tee v8_lamsel.log; exec bash"

./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_merge True --lab_exh_gain 1.5 --lab_mdl s0.1,s0.03 --lab_select True --lab_select_scorer mdls_0.1,mdls_0.03,soft_logit --lab_select_min_pos 100 --lab_eval_split valtest --lab_tag lamsel --lab_heads Bus:OutgoLane,Cyc:OutgoLane,Bus:IncomLane,Car:Brake,Car:IncomLane 2>&1 | tail -40


screen -dmS fitchk bash -c "cd ~/CauVid && for S in 500 2000; do ./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn --lab_select False --lab_check True --lab_merge True --lab_exh_gain 1.5 --lab_mdl s0.1,ws0.1 --lab_fit_steps \$S --lab_eval_split valtest --lab_tag fit\$S --lab_heads Bus:OutgoLane 2>&1 | tee v8_fit\$S.log; done; exec bash"

screen -dmS fitchk bash -c "cd ~/CauVid && for S in 500 2000; do ./run_roadpp_docker.sh --gpu 6 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn --lab_select False --lab_check True --lab_merge True --lab_exh_gain 1.5 --lab_mdl s0.1,ws0.1 --lab_fit_steps \$S --lab_eval_split valtest --lab_tag fit\$S --lab_heads Bus:OutgoLane 2>&1 | tee v8_fit\$S.log; done; exec bash"

./run_roadpp_docker.sh --gpu 6 --rule_paper -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --paper_rules "*_vt_p*.rules.pt" --paper_mlps 2048:0.2,2048:0 2>&1 | tee v8_paper.log


./run_roadpp_docker.sh --gpu 5 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \
  --run_id 20261125-v8_lab --lab_mlp_only True --lab_former joint --num_epochs 2 \
  --lab_heads Car:Brake,av:AV-Brake --lab_eval_split val 2>&1 | tee former_dbg.log


for m in time:5 factor:6 joint:0; do
  a=${m%%:*}; g=${m##*:}
  screen -dmS former_$a bash -c "./run_roadpp_docker.sh --gpu $g --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing \
    --shape_phases True --run_id 20261125-v8_lab --lab_mlp_only True --lab_former $a --lab_eval_split valtest \
    2>&1 | tee former_$a.log; exec bash"
done


V8="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100"
./run_roadpp_docker.sh --gpu 5 --former_clips -- $V8 --lab_former factor \
  --clip_heads Car:Jun --clip_videos 100 --num 2 --controls 0 2>&1 | tee former_clips_dbg.log


screen -dmS fclips bash -c "./run_roadpp_docker.sh --gpu 5 --former_clips -- $V8 --lab_former factor \
  2>&1 | tee former_clips.log; exec bash"

  ./run_roadpp_docker.sh --gpu 5 --event_whatif -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \
  --run_id 20261125-v8_lab --ev_video sumo_00473 --ev_agent 19 --ev_frame 57 --ev_head Car:Jun --ev_span 10 \
  2>&1 | tee whatif_00473.log
  ./run_roadpp_docker.sh --gpu 5 --event_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \
  --run_id 20261125-v8_lab --ev_video sumo_00473 --ev_agent 19 --ev_frame 57 --ev_head Car:Jun \
  2>&1 | tee event_rules_00473.log

./run_roadpp_docker.sh --gpu 7 --event_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \
  --run_id 20261125-v8_lab --ev_video sumo_00473 --ev_agent 19 --ev_frame 57 --ev_head Car:Jun \
  2>&1 | tee event_rules_00473.log

  ./run_roadpp_docker.sh --gpu 3 --rule_lab -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_soft logit --lab_mdl s0.1,hs0.1 --lab_fit_steps 2000 --lab_select False --lab_select_scorer mdlhs_0.1 --lab_check True --lab_merge True --lab_eval_split valtest --lab_tag jun_hard --lab_heads Car:Jun 2>&1 | tee v8_jun_hard.log


./run_roadpp_docker.sh --gpu 3 --event_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --ev_rules "*_vt_jun_hard" --ev_video sumo_00473 --ev_agent 19 --ev_frame 57 --ev_head Car:Jun 2>&1 | tee v8_jun_hard_event.log 

./run_roadpp_docker.sh --gpu 3 --event_whatif -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --ev_rules "*_vt_jun_hard" --ev_video sumo_00473 --ev_agent 19 --ev_frame 57 --ev_head Car:Jun --ev_span 10 2>&1 | tee v8_jun_hard_whatif.log

# Shift benchmark (2026-12-01; v3 2026-12-02: engine-controlled signals, A (1.0,0.4) B (0.7,0.7)): R3 with a spurious cue (the lead's IncatLft) by environment; flip test
screen -dmS shiftgen bash -c "./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_shift_v3 --shift --maps 40 --num 8000 --workers 16 2>&1 | tee logs/sumo_shift_v3_gen.log; exec bash"
# the end of the log: [Shift] R3 per environment (+cue / -cue p must flip between A/B and flip); then the exps
# sumo_shift_v3 (test = held-out A/B videos) and sumo_shift_v3_flip (same train / val, test = flip videos)
# overnight (2026-12-02): both shift exps, dataset -> prepare -> rules / rules+env check (z 2.5, 4) / AtomFormer
screen -dmS shift3 bash scripts/shift_night.sh 2 3      # GPUs for sumo_shift_v3 and sumo_shift_v3_flip; summary: logs/shift3_summary.txt

# AtomFormer errors (2026-12-02): census + twin analysis (same atom input, different outcome) + what world features separate the twins
screen -dmS ferr bash -c "./run_roadpp_docker.sh --gpu 3 --former_errors -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --fe_heads Car:Jun,av:AV-Brake 2>&1 | tee logs/former_errors.log; exec bash"

cd ~/CauVid && git pull && screen -dmS ferr bash -c "./run_roadpp_docker.sh --gpu 4 --former_errors -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --fe_heads Car:Jun,av:AV-Brake 2>&1 | tee logs/former_errors.log; exec bash"

# Predicate invention step 1 (2026-12-02): which world quantities (one generic grammar) each head needs beyond the AtomFormer
screen -dmS pinv bash -c "./run_roadpp_docker.sh --gpu 4 --pred_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor 2>&1 | tee logs/pred_invent.log; exec bash"

# Two-hop brake cascade (2026-12-02): composed one-hop rules vs the AtomFormer (A in the ego's lane brakes -> lead brakes -> ego)
screen -dmS cascade bash -c "./run_roadpp_docker.sh --gpu 4 --cascade -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor 2>&1 | tee logs/cascade.log; exec bash"

# World predicates as atoms (2026-12-02): rules / AtomFormer with and without the invented predicates (SUMO truth)
screen -dmS wpcmp bash scripts/wp_compare.sh 2 3     # GPUs: base, world; summary: sync/<time>_wp_compare/summary.md


cd ~/CauVid && git pull && screen -dmS wpcmp bash scripts/wp_compare.sh 6 7

# Counterfactual test (2026-12-02): the ego's lead made to brake (SUMO re-simulation of the v8 test videos); after wp_compare
screen -dmS cftest bash scripts/cf_test.sh 3     # pairs (CPU) + evaluation; report: sync/<time>_counterfactual/

cd ~/CauVid && git pull && screen -dmS cftest bash scripts/cf_test.sh 3

# How far ahead (2026-12-02): rules vs AtomFormer on ego turns, target window 1 / 3 / 5 s (--clause_slots), one GPU each
screen -dmS horizon bash scripts/horizon.sh 2 3 4     # summary: sync/<time>_horizon/summary.md


cd ~/CauVid && git pull && screen -dmS horizon bash scripts/horizon.sh 4 5 6

# Why did the ego brake? (2026-12-02) but-for causes by removal + re-simulation, v8 test videos (CPU)
screen -dmS why bash -c "./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_maps_v8_why --why_from sumo_maps_v8 --why_split_file /storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/step_dataset_output/atoms/split.json --why_split test --workers 16 2>&1 | tee logs/why_gen.log; exec bash"
# Why: evaluation (after the generator above and wp_compare's base rules): blamed object (occlusion) vs the but-for cause
screen -dmS whyeval bash -c "./run_roadpp_docker.sh --gpu 3 --why_eval -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --we_dataset sumo_maps_v8_why 2>&1 | tee logs/why_eval.log; exec bash"

# AtomFormer failure clips (2026-12-02): missed onsets (FN) and false alarms (FP) of the world-predicate former, with world quantities
screen -dmS fclips2 bash -c "./run_roadpp_docker.sh --gpu 3 --failure_clips -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --fc_heads Car:Jun,av:AV-Brake,Car:Stop --fc_rules '*_wpworld' --fc_num 6 2>&1 | tee logs/failure_clips.log; exec bash"

# Why eval v2 (2026-12-03): injected + butfor truths in parallel; probability and logit attribution, lift over lead_first, no-lead subset
screen -dmS whyeval2 bash -c "bash scripts/why_eval.sh 3 4; exec bash"

# Alarm-level evaluation (2026-12-03): rules vs former vs fusion at FA/min budgets (2-fold cross-fit thresholds), lead, chatter, calibration, ties
screen -dmS alarm bash -c "./run_roadpp_docker.sh --gpu 3 --alarm_eval -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --ae_rules '*_wpworld' 2>&1 | tee logs/alarm_eval.log; exec bash"

# Sparse confident rules (2026-12-03): <= 20 rules per head chosen on val (precision first, greedy cover), precision / recall on test vs full rules and former at the same number of alarms; unexplained onsets listed
screen -dmS sparse bash -c "./run_roadpp_docker.sh --gpu 3 --sparse_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --sp_rules '*_wpworld' --sp_heads av:AV-Brake,Car:Stop,Car:Jun,Ped:Xing 2>&1 | tee logs/sparse_rules.log; exec bash"

# Calibration check + sparse rules on all heads (2026-12-03): Platt-recalibrated former vs rules; sparse rules with label-defining literals excluded / kept
screen -dmS calsparse bash -c "bash scripts/calib_sparse.sh 2 3 4; exec bash"

# Predicate invention from boxes (2026-12-03): observable raw material only (boxes, classes, relations); per head high-recall predicates (val) checked on test; concept teacher: box predicates fitted to the hidden SUMO world concepts
screen -dmS boxinv bash -c "./run_roadpp_docker.sh --gpu 3 --box_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor 2>&1 | tee logs/box_invent.log; exec bash"

# Box predicate invention v2 (2026-12-03): + ego motion (TL boxes, scene looming, flow), compensated motion, own lead + queue, gestalt groups; concepts per row type vs trivial F1; head predicates recall >= 0.7, ANDs of two
screen -dmS boxinv2 bash -c "./run_roadpp_docker.sh --gpu 3 --box_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --bi_videos 300 2>&1 | tee logs/box_invent2.log; exec bash"

# Box predicates as atoms (2026-12-03, step 2): box_invent on the ego heads -> predicates.json -> box arm (data, rules bpbox, former) + sparse rules of base / box / world; summary with the share of the world predicates' gain recovered
screen -dmS bpcmp bash -c "bash scripts/bp_compare.sh 3 4 /storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/sync/20261203-120826_box_invent/predicates.json; exec bash"

### Why eval: paired significance (2026-12-03)
McNemar (exact) + 95% bootstrap CI of rules vs AtomFormer, overall / no lead cause / per cause kind, from the stored
per-event drops (`--we_from_json`, no models):
```
bash scripts/why_sig.sh
```

### Why eval: complexity or missing concept? (2026-12-03)
Top-1 per complexity bin vs chance, whom the misses blame, whether the true cause moves P at all (pedestrian / lead):
```
bash scripts/why_diag.sh
```

### Curriculum L0, pedestrians (2026-12-03)
sumo_ped_l0: same 40 random junctions, vehicle_rate 0.03 (v8 0.8), person_rate 0.05 (v8 0.15), until 800 R1
instances; then dataset, rules (tag pedl0), AtomFormer, sparse AV-Brake rules, why dataset, why_eval both truths.
Steps with existing results are skipped; rerun after a failure. Args: [GPU] [VEHICLE_RATE] [PERSON_RATE] [R1_TARGET]
```
screen -dmS pedl0 bash -c "bash scripts/ped_l0.sh 3; exec bash"
```

### R1 by hand in the rule language (2026-12-03, L0)
Arm A scope (other) (not bound across slots), arm B role xing_ped (the same pedestrian; own prepare, plus learned
rules with the role, tag pedl0x). hand_rules on av:AV-Brake, all train / val videos of sumo_ped_l0.
```
screen -dmS r1hand bash -c "bash scripts/r1_hand.sh 3; exec bash"
```

### The xing_ped role on v8 (2026-12-03)
Run 20261203-v8x_lab (--roles ahead,xing_ped): data, rules (tag v8x) + AtomFormer in parallel, why_eval both truths,
summary (AP base vs role; per-event McNemar base vs role models, per cause kind).
```
screen -dmS v8x bash -c "bash scripts/v8_xing.sh 3 4; exec bash"
```

### Why the ego brakes in L0 (2026-12-03)
Every ego AV-Brake onset of sumo_ped_l0 sorted into a scene category (R1 / R3 / red light / slower lead / pedestrian
ahead without R1 / junction turning / approach / after / open road); charts + rendered examples per non-R1 category.
CPU only, reads the synthetic dataset (NFS), any machine:
```
screen -dmS brakes bash -c "./run_roadpp_docker.sh --gpu none --brake_causes -- --exp sumo_ped_l0 --machine dgx-jing 2>&1 | tee logs/brake_causes.log; exec bash"
```

## bp_oracle (2026-12-03): oracle perception ladder (depth / lane / stop line) for the box predicates
v8 on felis (concept F1 per family, then the all-family atoms in rules + AtomFormer + sparse rules):
screen -dmS bporacle bash -c "bash scripts/bp_oracle.sh v8 6 7; exec bash"
L0 complexity check on gallus (plain box grammar on L0 vs v8):
screen -dmS bpl0 bash -c "bash scripts/bp_oracle.sh l0 0; exec bash"
Summaries: sumo_maps_v8/sync/<time>_bp_oracle/summary.md, sumo_ped_l0/sync/<time>_bp_oracle_l0/summary.md

## l0_depth (2026-12-03): L0 depth ladder (geo / size observable Z, oracle upper bound) + pedestrian concepts
gallus (L0 atoms there):
screen -dmS l0depth bash -c "bash scripts/l0_depth.sh 0 1; exec bash"
Summary: sumo_ped_l0/sync/<time>_l0_depth/summary.md (./sync_results.sh -e sumo_ped_l0)
felis (regenerate the L0 atoms on felis's local disk + fresh baseline run 20261204-pedl0f_lab):
screen -dmS l0depth bash -c "bash scripts/l0_depth.sh 2 2 regen; exec bash"

## ped_l0s (2026-12-03): L0 with the ego driving straight only (no turn slow-downs), whole L0 pipeline + brake_causes
felis:
screen -dmS pedl0s bash -c "bash scripts/ped_l0s.sh 2; exec bash"

## l0_depth on gallus (2026-12-04): L0s atoms rebuilt on gallus's local disk (deterministic stratified split)
screen -dmS l0depth bash -c "bash scripts/l0_depth.sh 1 3 l0s; exec bash"

## ped_l1 (2026-12-04): L0s + traffic (vehicle_rate 0.2) + lead rule R3, straight-only ego, whole pipeline + brake_causes
screen -dmS pedl1 bash -c "bash scripts/ped_l1.sh 4; exec bash"

## onset_dur (2026-12-04): onset (duration) atoms on L0s and L1, do R1 / R3 collapse to 1-2 rules each?
gallus:
screen -dmS onset bash -c "bash scripts/onset_dur.sh 1 3 4 6; exec bash"
Summary: sumo_ped_l1/sync/<time>_onset_dur/summary.md (./sync_results.sh -e sumo_ped_l1)

## unified_why (2026-12-04): L0s + L1 with roles ahead,xing_ped + onset (duration) atoms, incl. why_eval
gallus:
screen -dmS unified bash -c "bash scripts/unified_why.sh 0; exec bash"
Summary: sumo_ped_l1/sync/<time>_unified_why/summary.md (./sync_results.sh -e sumo_ped_l1)

## generalize (2026-12-04): generalization layer over the onset sparse rules (siblings, age ranges, substitutes)
gallus (after onset_dur):
screen -dmS gen bash -c "bash scripts/generalize.sh 1 3; exec bash"
Summary: sumo_ped_l1/sync/<time>_generalize_onset/summary.md (./sync_results.sh -e sumo_ped_l1)

## atoms_share (2026-12-04): move an experiment's local-disk atoms to another DGX through /storage-01
on the machine with the atoms:   bash scripts/atoms_share.sh push sumo_ped_l0s sumo_ped_l1
on the other machine:            bash scripts/atoms_share.sh pull sumo_ped_l0s sumo_ped_l1
afterwards (optional):           bash scripts/atoms_share.sh clean sumo_ped_l0s sumo_ped_l1

## unexplained_causes (2026-12-04): which brake causes the sparse rules leave unexplained (base / onset / unified)
on a machine with the atoms of sumo_ped_l0s / l1 (needs their split.json), no GPU, no docker:
python3 scripts/unexplained_causes.py
Summary: sumo_ped_l1/sync/<time>_unexplained_causes/summary.md (./sync_results.sh -e sumo_ped_l1)

## onset_geo (2026-12-04): onset atoms + geo/size box distance predicates on L0s and L1, unexplained causes, rule x cause
a machine with both atoms (felis after atoms_share.sh pull):
screen -dmS onsetgeo bash -c "bash scripts/onset_geo.sh 0 1 2 3; exec bash"
Summary: sumo_ped_l1/sync/<time>_onset_geo/summary.md (./sync_results.sh -e sumo_ped_l1)
Resume after the L1 rules OOM (fixed in rule_lab._fit_logit_big): RESUME=l1 bash scripts/onset_geo.sh 0 1 2 3

## bp_onset (2026-12-04): onsets of the distance box predicates (--box_pred_onsets True) on the unified representation
Car following / junction approach / pedestrian in the path as "the distance predicate just became true"; why_eval
recomputes the ego's box predicates without the removed agent's box. gallus (needs both predicates_*z_geosize.json):
screen -dmS bponset bash -c "bash scripts/bp_onset.sh 0 1 2 3; exec bash"
Summary: sumo_ped_l1/sync/<time>_bp_onset/summary.md (./sync_results.sh -e sumo_ped_l1)

## brake_random (2026-12-04): which ego brakes are random? predictability ceiling per brake cause from the SUMO state
a machine with both atoms, CPU only:
screen -dmS brandom bash -c "bash scripts/brake_random.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_brake_random/summary.md (./sync_results.sh -e sumo_ped_l1)

## junction_reach (2026-12-04): time to the junction as a concept; brake_causes with approach <= 60 m + car following
box_invent (geo/size) with the new world_preds w2 concepts junction_reach_lt_2/4/6, then the bp_onset representation
(tag <ds>ur), sparse, why_eval, unexplained_causes (re-categorised). felis:
screen -dmS jreach bash -c "bash scripts/junction_reach.sh 2 3 4 5; exec bash"
Summary: sumo_ped_l1/sync/<time>_junction_reach/summary.md (./sync_results.sh -e sumo_ped_l1)

## approach_profile (2026-12-05): what a junction approach looks like in the boxes, per 10 m before the stop line
Per distance bin: the light's box (visible share, height, tau = 2 / looming), other cues, truth; the process per
approach (light box appears, deceleration begins, brakes); AUC of "< c m" / "reach < s s" from the boxes, frame alone vs
+ last 3 s, with / without a light box. CPU only, L0s and L1 in parallel. felis:
screen -dmS approach bash -c "bash scripts/approach_profile.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_approach_profile_all/summary.md + png per level (./sync_results.sh -e sumo_ped_l1)

## prim_rules (2026-12-05): rules over predicates invented from fixed primitives (replaces bp: / av:), minutes per level
Objects, box quantities, rates, tau, counts, labels / families, events, selectors (any / centre / largest), negations;
beam search of conjunctions <= 3 on bit sets; self-check R1 / R3 in the primitives; explained share per cause. CPU. felis:
screen -dmS prim bash -c "bash scripts/prim_rules.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_prim_rules_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## concept_lag (2026-12-05): agent concepts from box changes, their time relation to AV-Brake, rules with them (p4)
A: stopped / same way / oncoming / crossing / slowing per agent from its box track + the scene's (SUMO truth teacher;
GBM vs <= 2-literal rule). B: scene / concept quantities over windows before the row, AUC lag profile, top -> atoms
(spec.json). C: prim_rules --pr_extra spec vs without. CPU only, L0s and L1 in parallel. felis:
screen -dmS clag bash -c "bash scripts/concept_lag.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_concept_lag_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## latent_cues (2026-12-05): which latent variable explains the weak cues before the missed brakes (causal check)
prim_rules --pr_latent True: enriched cue pool -> varimax factors; factor vs SUMO truth (junction distance / time,
lead gap / TTC, crossing pedestrians, red ...); conditional independence: share of the cues' information on the head
explained by each truth quantity (bias-corrected), per cause group; head from truth vs cues vs both. CPU. felis:
screen -dmS latent bash -c "bash scripts/latent_cues.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_latent_cues_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## concept_loop (2026-12-05): automatic concept selection -> sub-head rules -> invented predicate -> head rules
Candidates = SUMO world quantities of the ego's relations x deciles; scores common cause / relevance / not the head /
learnable / novelty; top 3 tried per round, kept if the head rules cover more train onsets; then prim_rules
--pr_inv spec vs without. CPU, L0s and L1 in parallel. felis:
screen -dmS cloop bash -c "bash scripts/concept_loop.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_concept_loop_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## truth_bound (2026-12-05): upper bound with SUMO truth concepts (wq:) as atoms vs without (analysis, tier C)
screen -dmS tbound bash -c "bash scripts/truth_bound.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_truth_bound_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## bk_split (2026-12-05): right of way as background knowledge (bk:, grounded by map truth) + invented perception
concept_loop --cp_force_top 3 (knowledge inputs excluded) -> perception predicates; prim_rules base | --pr_bk |
--pr_bk + --pr_inv. felis:
screen -dmS bksplit bash -c "bash scripts/bk_split.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_bk_split_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## event_keep (2026-12-05): keep rules by val event precision (--pr_keep_event) vs frame; hypotheses with events
Uses the perception spec of bk_split (logs/bk_<ds>_cp.log) + bk:. felis:
screen -dmS evkeep bash -c "bash scripts/event_keep.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_event_keep_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## fail_viz (2026-12-05): failure cases of the junction-approach brakes as images (keyframes + timeline)
Counts per cause x control x road x perception predicate fired; FV_NUM cases per group. felis (after bk_split):
screen -dmS failviz bash -c "bash scripts/fail_viz.sh; exec bash"
Results: <exp>/sync/<time>_fail_viz/fail_viz.md + cases/*.png (./sync_results.sh -e sumo_ped_l1 / sumo_ped_l0s)

## agent_concepts (2026-12-05): agent concepts invented automatically (world quantities x deciles), perceived from
the boxes, as agent labels c:... in prim_rules (--pr_agent_concepts); vs bk + perception predicates. felis:
screen -dmS agentc bash -c "bash scripts/agent_concepts.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_agent_concepts_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## horizon (2026-12-06): rules trained W frames ahead (--pr_window 5 / 20 / 30), base vs full (bk + inv + ac);
prediction horizon report (recall / event P / FA at 0.5..5 s; warning time per cause). felis:
screen -dmS horizon bash -c "bash scripts/horizon.sh; exec bash"
Summary: sumo_ped_l1/sync/<time>_horizon_all/summary.md (./sync_results.sh -e sumo_ped_l1)

## ped_l2 (2026-12-06): curriculum L2 overnight: ego may turn, vehicles 0.4 / s, pedestrians 0.08 / s, R1 + R3
gen -> atoms -> brake_causes -> approach_profile, prim base W5/W20, truth + hypotheses h24, concept_loop forced ->
prim bk+inv -> agent_concepts -> prim full W5/W20 -> fail_viz. felis:
screen -dmS pedl2 bash -c "bash scripts/ped_l2.sh 3; exec bash"
Summary: sumo_ped_l2/sync/<time>_l2_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## l2_turn (2026-12-06): L2 turn intent (q4: ego_turn_deg / ego_turn_next / ped_exit_cross_n) truth + hypotheses h5
screen -dmS l2turn bash -c "bash scripts/l2_turn.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_l2_turn/summary.md (./sync_results.sh -e sumo_ped_l2)

## l2_bk (2026-12-06): L2 with the route (bk:turn_next/left/right) + right of way as background knowledge
bk / full (bk + perception + agent concepts) at W 5 / 20, truth + h5 (exit crossing fixed, q5). felis:
screen -dmS l2bk bash -c "bash scripts/l2_bk.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_l2_bk/summary.md (./sync_results.sh -e sumo_ped_l2)

## l2_fail (2026-12-06): L2 failure cases grouped by rule set R / GBM detection (prim onset_cases + fail_viz --fv_prim)
screen -dmS l2fail bash -c "bash scripts/l2_fail.sh; exec bash"
Results: sumo_ped_l2/sync/<time>_fail_viz/ (./sync_results.sh -e sumo_ped_l2)

## timing (2026-12-06): rules say that, a model says when (prim_rules --pr_timing True), L1 / L2 base and full
screen -dmS timing bash -c "bash scripts/timing.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_timing_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## bk_nav (2026-12-06): navigation (route + distance / time to the stop line) as bk:, L1 / L2 bk and full, + timing
screen -dmS bknav bash -c "bash scripts/bk_nav.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_bk_nav_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## fail_remaining (2026-12-06): remaining errors with navigation bk (default for SUMO) + timing corrector, L1 / L2
screen -dmS failrem bash -c "bash scripts/fail_remaining.sh; exec bash"
Results: sumo_ped_l1 / sumo_ped_l2 sync/<time>_fail_viz/ (./sync_results.sh -e sumo_ped_l1 / -e sumo_ped_l2)

## baselines (2026-12-06): rules vs GBM vs AtomFormer vs rule-lab rules in one event evaluation (L1, L2; ego heads)
alarm_eval --ae_export (AtomFormer trained if missing) -> prim_rules --pr_ext per head (bk nav + timing). felis:
screen -dmS baselines bash -c "bash scripts/baselines.sh 3; exec bash"
Summary: sumo_ped_l2/sync/<time>_baselines_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## bk_nav2 (2026-12-06): navigation inside the junction (t / d since the stop line, t to the exit) in bk:, L1 / L2
screen -dmS bknav2 bash -c "bash scripts/bk_nav2.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_bk_nav2_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## lead_hw (2026-12-06): perceived headway (box-bottom depth / own speed) as a generic primitive + interval / onset
bk atoms + navigation inside the junction; L1 / L2 main + truth with hypotheses h6. Supersedes bk_nav2. felis:
screen -dmS leadhw bash -c "bash scripts/lead_hw.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_lead_hw_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## nav_baselines (2026-12-06): all models with the navigation knowledge (--world_preds nav = world_preds w3, the same as
bk:): rule lab + MLP, AtomFormer, alarm_eval export, prim_rules --pr_ext per ego head. L1 on gallus / felis, L2 on felis:
LEVELS=l2 screen -dmS navbl bash -c "bash scripts/nav_baselines.sh 3; exec bash"
Summary: sumo_ped_l2/sync/<time>_nav_baselines_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## agent_heads (2026-12-06): the ego's contributions carried over to the other agents' heads (prim_rules agent mode,
--pr_head <class>:<label>): per head box (self: + scene) and abk (+ the agent's bk: right of way of its arm, distance /
time to its stop line, required deceleration, headway / TTC to its lead, lead brakes; SUMO truth) with residual
invention + timing corrector; baselines GBM / AtomFormer / rule-lab rules (alarm_eval --ae_export per tube uid) in the
same per-track event evaluation. L2 on gallus (atoms in its local cache); PAR=6 prim runs at once:
screen -dmS agents bash -c "bash scripts/agent_heads.sh 3; exec bash"
Summary: sumo_ped_l2/sync/<time>_agent_heads_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## lead_ttc (2026-12-06): prim_rules p6 - closing speed / TTC / standing lead (v_obj) / own lane from the box depth and
the ego's speed (odometry), selector veh.lead (nearest in the ego's lane); main + truth with hypotheses/brake_h7.json:
screen -dmS leadttc bash -c "bash scripts/lead_ttc.sh; exec bash"          (LEVELS="l1 l2" for both levels)
Summary: sumo_ped_l2/sync/<time>_lead_ttc_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## tm_rules (2026-12-06): timing RULES (--pr_tm_rules, default on with --pr_timing): the corrector's features as binary
atoms, beam search on the frames after an R alarm, kept greedily on val at R's FA/min; vs the GBM corrector.
screen -dmS tmrules bash -c "bash scripts/tm_rules.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_tm_rules_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## scorecards (2026-12-06): prim_rules p6c --pr_scorecard (default on): integer points over <= 4/6/8/12 literals (R's
alarm one of them), alarm at a val threshold (FA/min <= R's); vs R and the GBM at the same FA/min. L2 brake / stop, L1:
screen -dmS cards bash -c "bash scripts/scorecards.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_scorecards_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## fail_now (2026-12-06): the current failures of L2 AV-Brake (rules R of p6, groups R hit / early / late / GBM only /
both missed; timeline with the TTC to the lead, truth and perceived):
screen -dmS failnow bash -c "bash scripts/fail_now.sh; exec bash"
Results: sumo_ped_l2/sync/<time>_fail_viz/ (./sync_results.sh -e sumo_ped_l2)

## cascade_rules (2026-12-06): multi-step reasoning: agent rules (--pr_head veh:Brake, box / abk) -> cascade_spec.json
-> ego AV-Brake with --pr_cascade (predicted agent label p:Brake in the language); vs the ego without it; W 5 / 20:
screen -dmS cascade bash -c "bash scripts/cascade_rules.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_cascade_rules_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## fail_lead (2026-12-06): --pr_min_lead 5 (an alarm must come >= 0.5 s before the onset) + per missed onset the
candidate rules that held and why they were dropped; then fail_viz (failures of R + timing, candidates per case):
screen -dmS faillead bash -c "bash scripts/fail_lead.sh; exec bash"
Results: sumo_ped_l2/sync/<time>_prim_rules_bk_ml5/, <time>_fail_viz/ (./sync_results.sh -e sumo_ped_l2)

## overnight (2026-12-06): the current best method (p6 + nav bk + timing corrector / rules + cascade p:Brake) on every
ego head (L2: Brake / Stop / Mov / TurLft / TurRht, L1: Brake / Stop / Mov; min lead 0 and 0.5 s) and 8 L2 agent heads
(box / abk), vs GBM / AtomFormer / rule-lab rules (all with nav knowledge) in one event evaluation; 2 GPUs:
GPUS="3 4" screen -dmS night bash -c "bash scripts/overnight.sh; exec bash"
Summary: sumo_ped_l2/sync/<time>_overnight_all/summary.md (./sync_results.sh -e sumo_ped_l2)

## roadpp_rules (2026-12-06): the method on ROAD++ (tier A: GT boxes + labels, p6 geometry with the Waymo camera,
ego speed from standing vehicles, no nav bk), every ego head x min lead 0 / 0.5 s + agent heads, cascade (box),
vs GBM / AtomFormer / rule-lab rules (trained if missing, run 20261206-rpp). dgx-g:
GPU=5 screen -dmS rpp bash -c "bash scripts/roadpp_rules.sh; exec bash"        (EXP=medium for a quicker run)
Summary: full/sync/<time>_roadpp_rules_all/summary.md (./sync_results.sh -e full)

## l1_finish (2026-12-06): finish L1 of overnight.sh (its rule lab was killed): rule lab (nav), export, L1 heads with
the baselines; when the machine is free:
GPU=3 screen -dmS l1fin bash -c "bash scripts/l1_finish.sh; exec bash"

## ego_alone (2026-12-07): the simplest scene, sumo_ego_l0 = the ego alone at the 40 junctions (no other vehicle, no
pedestrian; exp config sumo_ego_l0.json): gen, dataset, brake_causes, prim_rules AV-Brake / AV-Stop (timing,
min lead 0 / 0.5 s) vs GBM:
GPU=3 screen -dmS egoalone bash -c "bash scripts/ego_alone.sh; exec bash"
Summary: sumo_ego_l0/sync/<time>_ego_alone_all/summary.md (./sync_results.sh -e sumo_ego_l0)

## lead scene (2026-12-07): the ego + one lead vehicle in the same direction (sumo_gen --lead_only; nothing else),
the same check as ego_alone (rules + timing vs GBM, AV-Brake / AV-Stop, min lead 0 / 0.5 s):
NAME=sumo_lead_l0 GEN_FLAGS=--lead_only GPU=3 screen -dmS lead bash -c "bash scripts/ego_alone.sh; exec bash"
Summary: sumo_lead_l0/sync/<time>_ego_alone_all/summary.md (./sync_results.sh -e sumo_lead_l0)

## lead_check (2026-12-07): metric lateral atoms (latm / lat_out / lat_in / out_lane / left_of_me / right_of_me) and
the binomial keep test (--pr_keep_test binom, BH; default now; --pr_min_val_onsets 2) on the lead scene:
screen -dmS leadchk bash -c "bash scripts/lead_check.sh; exec bash"
Summary: sumo_lead_l0/sync/<time>_lead_check_all/summary.md (./sync_results.sh -e sumo_lead_l0)

## lead_contrast (2026-12-07): brake vs no brake with a lead (sumo_lead_l0): per feature AUC (ego bk / lead box /
lead truth), GBM + logistic per feature group and route, a depth-3 tree on ego + box:
./run_roadpp_docker.sh --gpu none --lead_contrast -- --exp sumo_lead_l0 --machine dgx-jing
Writes sumo_lead_l0/sync/<time>_lead_contrast/lead_contrast.md (./sync_results.sh -e sumo_lead_l0)

## cf_lead (2026-12-07): paired variants of the lead scene's test videos (orig / nocar / otherlane / samelane; the ego
untouched) -> prim_rules AV-Brake (min lead 0 / 0.5 s) -> per variant recall / FA of R, R + timing, GBM and the paired
onsets that flip (synth/sumo/cf_variants.py; prim_rules.json now has video_events):
screen -dmS cflead bash -c "bash scripts/cf_lead.sh; exec bash"
Summary: sumo_lead_cf/sync/<time>_cf_lead_all/ (./sync_results.sh -e sumo_lead_cf)

## why_lead (2026-12-07): the lead scene's test brakes by but-for cause (re-simulation without the other vehicle / with
the light green; the vehicle "lead" is always a candidate): caused by the other vehicle vs distractor vs red light;
recall of R, R + timing, GBM per group (cf_variants --mode why_eval on the latest lead_check runs):
screen -dmS whylead bash -c "bash scripts/why_lead.sh; exec bash"
Output: sumo_lead_l0/sync/<time>_why_lead/ (./sync_results.sh -e sumo_lead_l0)
