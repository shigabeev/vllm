#!/usr/bin/env bash
set -euo pipefail

checkpoint="$(cd -- "$1" && pwd)"
inputs="$(cd -- "$2" && pwd)"
gpu="${3:-1}"
port="${4:-18142}"
image="${5:-codex-vllm-0959:dev}"
extra=("${@:6}")

exec docker run --rm -i --name "vllm-0959-$port" --gpus "device=$gpu" \
    --shm-size=2g -p "127.0.0.1:$port:8000" \
    --env CUDA_LAUNCH_BLOCKING --env VLLM_GGUF_USE_CUDA \
    --env PYTORCH_CUDA_ALLOC_CONF \
    -v "$checkpoint:/checkpoint:ro" -v "$inputs:/inputs:ro" \
    --entrypoint bash "$image" -se -- "${extra[@]}" <<'CONTAINER'
trunk=/checkpoint/Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf
ple=/checkpoint/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf
adapter=/checkpoint/Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf
mkdir /tmp/compact-config
python3 -m vllm_gguf_plugin.qwen4_exp_config \
    --config /inputs/config.json --index /inputs/model.safetensors.index.json \
    --trunk "$trunk" --ple "$ple" --adapter "$adapter" \
    --output /tmp/compact-config/config.json

exec vllm serve "$trunk" --served-model-name candidate \
    --hf-config-path /tmp/compact-config --tokenizer /inputs \
    --quantization gguf --load-format gguf --dtype bfloat16 \
    --engram-config '{"disk_offload":true}' --enforce-eager \
    --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 1024 \
    --kv-cache-memory-bytes 1073741824 --enable-prefix-caching "$@"
CONTAINER
