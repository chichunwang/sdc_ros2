#!/usr/bin/env bash
# doc 06 §5 Track02 reproduction check on a new machine: run the reference variants as full runs and compare the
# submission SHA256 / Dev HOTA with the old-machine values. Run on the host from final/:  scripts/t2/repro_check.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
BASE='rider_mode=require+rider_min_ratio=0.5'
V5A="$BASE+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1"
VT3="$V5A+tent_same_class=1+max_out_range_car=45+act_max_range_car=45+seg=m2f_cs+scooter_road_min=0.5"
VT5="$VT3+flow=raft_l+flow_mode=confirm"
declare -A OLD=(
  [1A]='56be9d2253356c2274c082db6ec03702a32492ca22d3b3d30a52049a0c4b304f 53.68'
  [5A]='ed9839daca696f1c0d27dc901a4d4d70f71528ab2e8d3347ee897958ee34ffea 53.94'
  [T2-3]='42afaf9cc60e3a6d99409efe9fa1be59f0443335273fbca7b1dcc21c9811ff4c 55.33'
  [T2-5]='18561628c64cc32f3e8476bbc24e6389aaa2178cc836e4ac35c0c91e1718632c 55.86'
)
declare -A VAR=([1A]="$BASE" [5A]="$V5A" [T2-3]="$VT3" [T2-5]="$VT5")
for name in 1A 5A T2-3 T2-5; do
  out=$(sg docker -c "scripts/dev.sh exec python scripts/run_track.py --track 02 --kind full --variant '${VAR[$name]}' --note 'migration check $name'" 2>&1)
  run=$(echo "$out" | grep -o 'track02_full_[0-9_]*' | head -1)
  sha=$(python3 -c "import json;d=json.load(open('outputs/run/$run/test_info.json'));print(d.get('submission_sha256',''), '%.2f'%d.get('dev_hota',{}).get('score',float('nan')))")
  echo "$name run=$run new=[$sha] old=[${OLD[$name]}]"
done
