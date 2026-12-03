FROM vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

RUN gguf_wheel=vllm_gguf_plugin-0.0.5-cp310-abi3-manylinux_2_28_x86_64.whl \
    && curl -fsSL "https://github.com/vllm-project/vllm-gguf-plugin/releases/download/v0.0.5/${gguf_wheel}" -o "/tmp/${gguf_wheel}" \
    && printf 'e795779830ad8907cb0e51bf661dd7784ebaf244b0b324af07a8d3925b6a9739  /tmp/%s\n' "$gguf_wheel" | sha256sum -c - \
    && uv pip install --system --no-deps "/tmp/${gguf_wheel}" \
    && rm "/tmp/${gguf_wheel}"

COPY gguf/ /usr/local/lib/python3.12/dist-packages/gguf/
COPY vllm_gguf_plugin/ /usr/local/lib/python3.12/dist-packages/vllm_gguf_plugin/
COPY ngram_embedding.py /usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py
