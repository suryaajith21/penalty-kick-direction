#!/bin/bash
# bash reproduce.sh final  -> rebuild the submitted CSV from the saved member predictions (CPU, seconds)
# bash reproduce.sh all    -> print the full training chain
set -e
cd "$(dirname "$0")"
if [ "${1:-all}" = "final" ]; then
  python scripts/make_final.py --tag v34e
  echo "wrote artifacts/submissions/stack_v34e_dup.csv"
  exit 0
fi
cat <<'EOF'
# 0. data
# Place the original dataset under data/, or set PK_DATA to its location.

# 1. frames, detection (GPU), role model (GPU)
python scripts/run_s0.py --out artifacts/s0 --workers 8 --folds artifacts/folds.csv
python scripts/run_s1.py --frames artifacts/s0 --out artifacts/s1
python scripts/run_s2.py --frames artifacts/s0 --det artifacts/s1 --out artifacts/s2 --folds artifacts/folds.csv --step dataset
python scripts/run_s2.py --frames artifacts/s0 --det artifacts/s1 --out artifacts/s2 --folds artifacts/folds.csv --step train
python scripts/run_s2.py --frames artifacts/s0 --det artifacts/s1 --out artifacts/s2 --folds artifacts/folds.csv --step predict

# 2. roles, tracks, camera, crops, pose, features, GBDT members m1 / m1k (CPU)
python scripts/run_mac_pipeline.py --s0 artifacts/s0 --s1 artifacts/s1 --out artifacts --role-dets artifacts/s2/role_model_dets.parquet
python scripts/run_models.py --stage m1 --m1-tag m1c --canon
python scripts/run_m1a.py --work work_m1a --write

# 3. pose transformer members
python scripts/run_models.py --stage m2 --m2-tag m2
python scripts/run_models.py --stage m2 --m2-tag m2k --m2-roles kicker
python scripts/run_models.py --stage m2 --m2-tag m2kc --m2-roles kicker --m2-canon
python scripts/run_models.py --stage m2 --m2-tag m2g --m2-roles keeper

# 4. video members (one A100 per command; --worker lists the folds a process runs; weights are downloaded to --wroot)
cp artifacts/folds.csv artifacts/s2/folds.csv
COMMON=(--data "${PK_DATA:-data}" --s2 artifacts/s2 --work artifacts/m4 --wroot weights --worker 0,1,2,3,4 --epochs 10 --workers 8 --arch videomae)
FIX="--crop_k 2.2 --tsample --no_end_jitter --tta_views 3 --save_from 6 --save_every 2"
LARGE="--model videomae-large-finetuned-kinetics --bs 6 --lr_bb 2e-5"
HUGE="--model videomae-huge-finetuned-kinetics --bs 4 --lr_bb 1.5e-5"
#   keeper member (VideoMAE-Base on the keeper window, original recipe)
python scripts/run_m4.py "${COMMON[@]}" --role keeper --model videomae-base-finetuned-kinetics --save_from 8 --save_every 1 --prefix m4v
python scripts/assemble_m4.py --src artifacts/m4 --prefix m4vg --epochs 8,10 --name m4vg
#   kicker seeds with the input fixes (teachers for the pseudo-labels; each run is one seed)
for P in m4Lt m4Lt2 m4Lt3 m4Lt4 m4Lt5; do python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $LARGE --prefix $P; done
for P in m4Ht m4Ht2 m4Ht3; do python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $HUGE --prefix $P; done
for P in m4Lt m4Lt2 m4Lt3 m4Lt4 m4Lt5 m4Ht m4Ht2 m4Ht3; do python scripts/assemble_m4.py --src artifacts/m4 --prefix $P --epochs 8,10 --name $P; done
#   pseudo-label round 1
python scripts/make_pseudo.py --members m4Lt,m4Lt2,m4Lt3,m4Lt4,m4Lt5,m4Ht,m4Ht2,m4Ht3 --epochs 8,10 --min 0.6 --out artifacts/pseudo_kick_v2.csv
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $LARGE --pseudo artifacts/pseudo_kick_v2 --pseudo_min 0.7 --prefix m4LtP
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $HUGE  --pseudo artifacts/pseudo_kick_v2 --pseudo_min 0.7 --prefix m4HtP
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $LARGE --pseudo artifacts/pseudo_kick_v2 --pseudo_min 0.7 --prefix m4LtPb
for P in m4LtP m4HtP m4LtPb; do python scripts/assemble_m4.py --src artifacts/m4 --prefix $P --epochs 8,10 --name $P; done
#   pseudo-label round 2, and the lower-body Huge member
python scripts/make_pseudo.py --members m4Lt,m4Lt2,m4Lt3,m4Lt4,m4Lt5,m4Ht,m4Ht2,m4Ht3,m4LtP,m4HtP,m4LtPb --epochs 8,10 --min 0.6 --out artifacts/pseudo_kick_v3.csv
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $LARGE --pseudo artifacts/pseudo_kick_v3 --pseudo_min 0.7 --prefix m4LtP2
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $HUGE  --pseudo artifacts/pseudo_kick_v3 --pseudo_min 0.7 --prefix m4HtP2
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $HUGE  --pseudo artifacts/pseudo_kick_v3 --pseudo_min 0.7 --crop_part lower --prefix m4HtPl
for P in m4LtP2 m4HtP2 m4HtPl; do python scripts/assemble_m4.py --src artifacts/m4 --prefix $P --epochs 8,10 --name $P; done
#   pseudo-label round 3
python scripts/make_pseudo.py --members m4Lt,m4Lt2,m4Lt3,m4Lt4,m4Lt5,m4Ht,m4Ht2,m4Ht3,m4LtP,m4HtP,m4LtPb,m4LtP2,m4HtP2 --epochs 8,10 --min 0.6 --out artifacts/pseudo_kick_v4.csv
python scripts/run_m4.py "${COMMON[@]}" $FIX --role kicker $LARGE --pseudo artifacts/pseudo_kick_v4 --pseudo_min 0.7 --prefix m4LtP3
python scripts/assemble_m4.py --src artifacts/m4 --prefix m4LtP3 --epochs 8,10 --name m4LtP3
python scripts/average_members.py --members m4LtP,m4LtP2,m4LtP3 --name m4LtPx3

# 5. duplicates, stack, submission
python scripts/find_dups.py --s0 artifacts/s0 --out artifacts/s7/dup_Cmin.npy
python scripts/make_final.py --tag v34e
EOF
