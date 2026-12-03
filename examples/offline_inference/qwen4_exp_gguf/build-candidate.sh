#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
    printf 'Usage: %s [vllm-checkout] [image-tag]\n' "${0##*/}" >&2
    exit 2
fi

example="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkout="${1:-}"
if [[ -z "$checkout" ]]; then
    checkout="$(git -C "$example" rev-parse --show-toplevel 2>/dev/null)" \
        || checkout="$example/../vllm"
fi
image="${2:-codex-vllm-0959:dev}"
ple="$checkout/vllm/models/qwen4_exp/nvidia/ngram_embedding.py"

for input in "$example/Dockerfile" "$example/gguf-plugin.patch" "$ple"; do
    if [[ ! -r "$input" ]]; then
        printf 'Missing build input: %s\n' "$input" >&2
        exit 1
    fi
done

scratch="$(mktemp -d "${TMPDIR:-/tmp}/vllm-0959-build.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT

fetch_source() {
    local url="$1" revision="$2" destination="$3"
    git init --quiet "$destination"
    GIT_TERMINAL_PROMPT=0 git -C "$destination" fetch --quiet --depth=1 "$url" "$revision"
    git -C "$destination" checkout --quiet --detach "$revision"
}

stage_python_package() {
    local source="$1" destination="$2" path output
    test -f "$source/__init__.py"
    while IFS= read -r -d '' path; do
        output="$destination/${path#"$source"/}"
        mkdir -p -- "${output%/*}"
        cp -- "$path" "$output"
    done < <(find "$source" -type f -name '*.py' -print0)
    test -f "$destination/__init__.py"
}

fetch_source https://github.com/vllm-project/vllm-gguf-plugin.git \
    497542d12327a67f806345438238ea702cadd824 "$scratch/plugin"
git -C "$scratch/plugin" apply "$example/gguf-plugin.patch"
fetch_source https://github.com/ggml-org/llama.cpp.git \
    b1b770d90d94cad9e9ea5b993bdbc383a522fb28 "$scratch/llama"

context="$scratch/context"
mkdir -- "$context"
stage_python_package "$scratch/plugin/vllm_gguf_plugin" "$context/vllm_gguf_plugin"
stage_python_package "$scratch/llama/gguf-py/gguf" "$context/gguf"
cp -- "$ple" "$context/ngram_embedding.py"
cp -- "$example/Dockerfile" "$context/Dockerfile"
docker build --platform linux/amd64 --tag "$image" "$context"
