#!/bin/bash
# Reproduce the six Qwen3.6-35B-A3B MoNe checkpoints (bf16, NVFP4, FP8 x 20%/25% sparsity).
# Expects two 80GB GPUs (one sparsity per GPU). Outputs go to $WORK_DIR.
set -euo pipefail
cd "$(dirname "$0")"
export WORK_DIR=${WORK_DIR:-$PWD/mone_qwen36}
PYTHON=${PYTHON:-python}
mkdir -p "$WORK_DIR"

[ -d "$WORK_DIR/calib_mix" ] || $PYTHON prepare_data.py
[ -d "$WORK_DIR/Qwen3.6-35B-A3B-FP8-CT-nomtp" ] || $PYTHON convert_fp8.py

calibrate() { # tag model processor name
  for pair in "0 0.20 20" "1 0.25 25"; do
    read -r gpu sparsity pct <<< "$pair"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON run_mone.py $sparsity "$2" "$3" "$4" \
      > "$WORK_DIR/run_$1_mone$pct.log" 2>&1 &
  done
  wait
  grep -h "Packing\|GDN calls\|DONE" "$WORK_DIR"/run_$1_mone*.log
}
NVFP4=$(hf download RedHatAI/Qwen3.6-35B-A3B-NVFP4 --quiet)
calibrate bf16 Qwen/Qwen3.6-35B-A3B Qwen/Qwen3.6-35B-A3B Qwen3.6-35B-A3B
calibrate nvfp4 "$NVFP4" "$NVFP4" Qwen3.6-35B-A3B-NVFP4
calibrate fp8 "$WORK_DIR/Qwen3.6-35B-A3B-FP8-CT-nomtp" RedHatAI/Qwen3.6-35B-A3B-FP8 Qwen3.6-35B-A3B-FP8

# restore the original quantized expert tensors (and FP8 MTP) into the quantized outputs
for kind in NVFP4 FP8; do
  [ $kind = NVFP4 ] && original=$NVFP4 || original=$WORK_DIR/Qwen3.6-35B-A3B-FP8-CT
  for pct in 20 25; do
    name=Qwen3.6-35B-A3B-$kind-MoNe-$pct
    $PYTHON repack_quantized_experts.py "$original" "$WORK_DIR/$name" "$WORK_DIR/repacked/$name" \
      > "$WORK_DIR/repack_$name.log" 2>&1 &
  done
  wait
done
echo "done: bf16 outputs in $WORK_DIR, quantized outputs in $WORK_DIR/repacked"
