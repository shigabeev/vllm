# Build the Flash-Next GGUF vLLM prototype

Use the vLLM fork that contains this example. The container targets Linux
x86-64 with CUDA 13.0. Building requires Git and Docker. Serving requires an
NVIDIA GPU and NVIDIA Container Toolkit.

From this directory, build the image.

```bash
bash build-candidate.sh
```

The script uses the vLLM 0.34.0 image pinned by digest in [Dockerfile](Dockerfile).
It verifies the CUDA plugin wheel by SHA-256 during the build. It applies the
local plugin patch to the pinned plugin source and overlays those Python files,
the pinned GGUF Python reader, and this fork's packed PLE implementation.
[Plugin source](https://github.com/vllm-project/vllm-gguf-plugin/tree/497542d12327a67f806345438238ea702cadd824)
· [llama.cpp b12359](https://github.com/ggml-org/llama.cpp/tree/b1b770d90d94cad9e9ea5b993bdbc383a522fb28)

To specify a checkout or image tag, run
`bash build-candidate.sh /path/to/vllm codex-vllm-0959:dev`.

## Run the local smoke configuration

Use the Hugging Face CLI to download the three released GGUFs and the base
model's tokenizer and metadata. The launch script mounts these directories
read-only at runtime.

```bash
cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/flash-next-0959"
hf download frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF \
  --include 'checkpoint/*.gguf' --local-dir "$cache_dir/release"
hf download Qwen/Qwen3.8-Flash-Next \
  config.json model.safetensors.index.json tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 812d96e10a0dd82b69d749e68693698cf6c36daa --local-dir "$cache_dir/inputs"
bash run-candidate.sh "$cache_dir/release/checkpoint" "$cache_dir/inputs" 0 18142
```

In another terminal, wait for the health check to return HTTP 200 before
sending a completion. The example uses one GPU, eager execution, and a
4,096-token context.

```bash
curl -fsS http://127.0.0.1:18142/health
curl -fsS http://127.0.0.1:18142/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"candidate","messages":[{"role":"user","content":"What is 6 × 7? Answer in one sentence."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Reuse the release benchmarks

Use the released reproduction workspace and its original grader. Start the server
with prefix caching disabled and record the image digest with the run.

```bash
bash run-candidate.sh "$cache_dir/release/checkpoint" "$cache_dir/inputs" 0 18142 \
  codex-vllm-0959:dev --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 2147483648 --no-enable-prefix-caching
python3 benchmark_vllm.py --replay-dir /path/to/reproduction \
  --model candidate --port 18142 --output /path/to/run/responses.jsonl
```

The driver verifies the three original task-manifest hashes and prints the
unchanged grader command. The eager launch above provides a first serving
configuration for validating the port.

## Lower VRAM with CUDA graphs and prefix caching

This configuration uses vLLM's layer prefetcher for the down projections and
hyperconnection weights. It retains four request slots and a 4,096-token limit
per request. Host transfers trade some decode throughput for lower GPU memory.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash run-candidate.sh "$cache_dir/release/checkpoint" "$cache_dir/inputs" 0 18142 \
  codex-vllm-0959:dev --no-enforce-eager --max-num-batched-tokens 256 \
  --kv-cache-memory-bytes 2147483648 --offload-backend prefetch \
  --offload-group-size 1 --offload-num-in-group 1 --offload-prefetch-step 1 \
  --offload-params w2_weight attn_hyper_connection mlp_hyper_connection
```
