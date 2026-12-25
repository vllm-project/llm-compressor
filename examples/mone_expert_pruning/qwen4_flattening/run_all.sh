#!/bin/bash
# Reproduce the six Qwen4-35B-A3B MoNe checkpoints (bf16, NVFP4, FP8 x 20%/25% sparsity).
# Expects two 80GB GPUs (one sparsity per GPU), and transformers>=5.26 with
# kernels>=0.19.1 and tiktoken. Outputs go to $WORK_DIR.
set -euo pipefail
cd "$(dirname "$0")"
export WORK_DIR=${WORK_DIR:-$PWD/mone_qwen4}
PYTHON=${PYTHON:-python}
mkdir -p "$WORK_DIR"

NVFP4=$(hf download RedHatAI/Qwen4-35B-A3B-NVFP4 --quiet)
[ -d "$WORK_DIR/calib_mix" ] || $PYTHON prepare_data.py
[ -d "$WORK_DIR/Qwen4-35B-A3B-FP8-CT-nomtp" ] || $PYTHON convert_fp8.py
# quantized MTP weights can't pass through calibration: calibrate without MTP, then
# restore it (and the original config) when repacking
[ -d "$WORK_DIR/Qwen4-35B-A3B-NVFP4-nomtp" ] || \
  $PYTHON make_nomtp_view.py "$NVFP4" "$WORK_DIR/Qwen4-35B-A3B-NVFP4-nomtp"

calibrate() { # tag model processor name
  for pair in "0 0.20 20" "1 0.25 25"; do
    read -r gpu sparsity pct <<< "$pair"
    CUDA_VISIBLE_DEVICES=$gpu $PYTHON run_mone.py $sparsity "$2" "$3" "$4" \
      > "$WORK_DIR/run_$1_mone$pct.log" 2>&1 &
  done
  wait
  grep -h "Overriding\|Packing\|calls with\|DONE" "$WORK_DIR"/run_$1_mone*.log
}
calibrate bf16 Qwen/Qwen4-35B-A3B Qwen/Qwen4-35B-A3B Qwen4-35B-A3B
calibrate nvfp4 "$WORK_DIR/Qwen4-35B-A3B-NVFP4-nomtp" "$NVFP4" Qwen4-35B-A3B-NVFP4
calibrate fp8 "$WORK_DIR/Qwen4-35B-A3B-FP8-CT-nomtp" Qwen/Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-FP8

# restore the original quantized expert tensors and every unmodified tensor
for kind in NVFP4 FP8; do
  [ $kind = NVFP4 ] && original=$NVFP4 || original=$WORK_DIR/Qwen4-35B-A3B-FP8-CT
  for pct in 20 25; do
    name=Qwen4-35B-A3B-$kind-MoNe-$pct
    $PYTHON repack_quantized_experts.py "$original" "$WORK_DIR/$name" "$WORK_DIR/repacked/$name" \
      > "$WORK_DIR/repack_$name.log" 2>&1 &
  done
  wait
done
echo "done: bf16 outputs in $WORK_DIR, quantized outputs in $WORK_DIR/repacked"
