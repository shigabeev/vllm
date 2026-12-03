# Run Flash-Next GGUF on vLLM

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
  --revision b9f63a9f1a9394c414a7b1d6f1db10e7a434dc2b \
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
image_id="$(docker image inspect --format '{{.Id}}' codex-vllm-0959:dev)"
python3 benchmark_vllm.py --replay-dir /path/to/reproduction \
  --model candidate --port 18142 --output /path/to/run/responses.jsonl \
  --runtime-id "$image_id|eager|batch512|kv2GiB|prefix-disabled"
```

The driver verifies the three original task-manifest hashes and prints the
unchanged grader command. Run that command, then compare the results with the
pinned release. The comparison exits with an error if any primary score falls
below the llama.cpp result. [Release reproduction code](https://github.com/shigabeev/Qwen3.8-Flash-Next-0.959bits-GGUF/tree/b558de70839c6a64e196b25361cd38a3cb8290c1)

```bash
python3 compare_vllm.py --replay-dir /path/to/reproduction \
  --responses /path/to/run/responses.jsonl
```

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

## Validation on an RTX 4090

The lower-VRAM profile loaded the three pinned release files together. Its
worker peaked at 15,356 MiB during startup. The same checkpoint peaked at
14,634 MiB in the llama.cpp worker on the same card. vLLM reserved 17,749 KV
tokens and served four simultaneous prompts of about 3,500 tokens, each with a
32-token completion and zero preemptions. The worker used 15,048 MiB during that
check.

The runtime captured piecewise and full CUDA graphs. A 3,530-token request
reused 3,200 prefix tokens on a warm repeat. After cache pressure it reused zero
and gave the same answer. Closing a stream released its active cache in about
0.26 seconds. The worker held at 15,048 MiB through 880 independently sampled
requests, with a 52 KiB rise in host RSS. A separate GPU job ended isolated
sampling. In a separate 51-minute eager run, worker VRAM stayed within 2 MiB
after warmup.

The full matched benchmark used the eager profile and the released grader.

| Benchmark | llama.cpp | vLLM |
| --- | ---: | ---: |
| HumanEval | 144/164 | 144/164 |
| HumanEval+ | 137/164 | 137/164 |
| GSM8K | 156/256 | 157/256 |
| GPQA Diamond | 47/198 | 50/198 |

Keeping the checkpoint's FP32 router weights and logits brought GSM8K from
146/256 in the first vLLM build to 157/256. The new build matched or exceeded
all four full scores. On the frozen outside-screen subset, HumanEval+ scored
118/140 against 119/140. GSM8K and GPQA each scored one item above their subset
reference. The lower-VRAM profile matched every per-item grade from eager mode
on 32 frozen prompts, with 27 identical response texts. Stock vLLM and the rebuilt
fork matched greedy outputs, token usage, finish reasons and prefix reuse on
pinned dense Qwen3 and tiny Qwen3MoE controls.

## 8K single-request comparison

Use the lower-VRAM command above with these additional flags for the tested
8,192-token configuration.

```text
--max-model-len 8192 --max-num-seqs 1 --no-enable-prefix-caching
```

Both engines used the same three GGUF files on one RTX 4090. Each received the
same prompt token IDs and generated 64 greedy tokens. Each input length had one
timed trial after warmup, with prefix reuse disabled. Both engines returned the
same completion text for each prompt.

| Input tokens | Runtime | Prefill tok/s | Decode tok/s | Request wall time |
| ---: | --- | ---: | ---: | ---: |
| 4,089 | llama.cpp b12359 | 1,175 | 22.66 | 6.26 s |
| 4,089 | vLLM 0.34.0 fork | 453 | 5.16 | 21.24 s |
| 7,673 | llama.cpp b12359 | 1,216 | 22.62 | 9.10 s |
| 7,673 | vLLM 0.34.0 fork | 431 | 4.26 | 32.58 s |

Worker VRAM peaked at 14,092 MiB for llama.cpp and 15,356 MiB for vLLM.
vLLM used 14,830 MiB during the timed requests. The vLLM profile used CUDA
graphs, weight prefetch, 2 GiB of KV memory and 256 batch tokens. llama.cpp
used flash attention, FP16 KV, a 1,024-token batch and 512-token microbatch.
Phase rates come from each engine's timing counters. Request wall time uses
one shared client measurement method.

Validation covers 4K and 8K single-GPU text inference on the RTX 4090 (SM89),
with pipeline, tensor, and expert parallel sizes of one.
