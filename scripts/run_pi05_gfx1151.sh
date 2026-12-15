#!/usr/bin/env bash
# Launch an opt-in 32-row pi0.5 server from a Linux HIP build tree.
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: bash $0 BUILD_DIR MODEL.gguf [vla-server options]" >&2
    exit 2
fi
build=$(realpath "$1")
model=$2
shift 2
route="$build/libvla_rocblas_action_route.so"
if [[ ! -x "$build/vla-server" || ! -r "$route" ]]; then
    echo "Build vla-server with GGML_HIP, VLA_HIP_VISION and VLA_HIP_ACTION_ROUTE enabled." >&2
    exit 1
fi
export VLA_PI05_ACTION_ROWS=32
export VLA_EXPERIMENT_BATCH_VIEWS=1 VLA_EXPERIMENT_QKV_MERGE=1
export VLA_EXPERIMENT_VIT_LAYERNORM=1 VLA_EXPERIMENT_V_BIAS_TRANSPOSE=1
export VLA_EXPERIMENT_HIP_FFN_BF16=1
export ROCBLAS_USE_HIPBLASLT=1 ROCBLAS_USE_HIPBLASLT_BATCHED=0
export LD_PRELOAD="$route${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$build/vla-server" --bind tcp://127.0.0.1:5569 --num-steps 10 --timing-detail phase "$@" "$model"
