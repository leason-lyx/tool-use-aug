#!/usr/bin/env bash
# Launch a local backend. The evaluator and the server can use different uv environments.
set -euo pipefail
cd "$(dirname "$0")/.."
engine=${1:?Specify vllm-original, bfcl-sglang, sglang or vllm}
model=${2:-"$PWD/model_checkpoints/Qwen3-1.7B"}
port=${LOCAL_SERVER_PORT:-8107}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_NO_USAGE_STATS=1
bypass=${NO_PROXY:-}
if [[ -n ${no_proxy:-} && "${no_proxy:-}" != "$bypass" ]]; then
    bypass="${bypass:+$bypass,}$no_proxy"
fi
export NO_PROXY="127.0.0.1,localhost${bypass:+,$bypass}"
export no_proxy="$NO_PROXY"
if [[ -n ${CUDA_COMPAT_DIR:-} ]]; then
    [[ -r "$CUDA_COMPAT_DIR/libcuda.so.1" ]] || { echo "Missing libcuda.so.1 in $CUDA_COMPAT_DIR" >&2; exit 1; }
    export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
case "$engine" in
    vllm-original)
        export VLLM_USE_V1=0
        command=(uv run --locked vllm serve "$model")
        defaults=(--dtype bfloat16 --tensor-parallel-size 1 \
            --gpu-memory-utilization 0.35 --seed 42 --enforce-eager --disable-log-requests)
        ;;
    bfcl-sglang)
        command=(uv run --project configs/backends/bfcl-sglang --locked python -m sglang.launch_server --model-path "$model")
        defaults=(--dtype bfloat16 --mem-fraction-static 0.35 --random-seed 42 \
            --disable-cuda-graph --disable-radix-cache)
        ;;
    sglang)
        command=(uv run --project configs/backends/sglang --locked sglang serve --model-path "$model")
        defaults=(--dtype bfloat16 --mem-fraction-static 0.35 --random-seed 42 \
            --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled --disable-radix-cache)
        ;;
    vllm)
        command=(uv run --project configs/backends/vllm --locked vllm serve "$model")
        defaults=(--dtype bfloat16 --gpu-memory-utilization 0.35 --seed 42 \
            --enforce-eager --no-enable-prefix-caching)
        ;;
    *)
        echo "Usage: bash scripts/serve_backend.sh BACKEND [MODEL_PATH [SERVER_OPTIONS...]]" >&2
        exit 2
        ;;
esac

if [[ "$engine" == sglang || "$engine" == vllm ]]; then
    backend_project="$PWD/configs/backends/$engine"
    toolkit="$backend_project/.venv/lib/python3.12/site-packages/nvidia/cu13"
    # On a fresh checkout, install the project before looking for its compiler.
    if [[ ! -x "$toolkit/bin/nvcc" ]]; then
        uv sync --project "$backend_project" --python 3.12 --locked
    fi
    export CUDA_HOME="$toolkit"
    export PATH="$toolkit/bin:$PATH"
    # FlashInfer links with -lcudart. The CUDA runtime wheel ships the SONAME only.
    link_dir="$backend_project/.venv/cuda-link"
    mkdir -p "$link_dir"
    ln -sfn "$toolkit/lib/libcudart.so.13" "$link_dir/libcudart.so"
    export LIBRARY_PATH="$link_dir:$toolkit/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

# Keep the standalone launch defaults for existing callers. The JSON runner
# supplies its complete argument list after the model path.
if (( $# > 2 )); then
    defaults=("${@:3}")
fi
exec "${command[@]}" "${defaults[@]}" --host 127.0.0.1 --port "$port"
