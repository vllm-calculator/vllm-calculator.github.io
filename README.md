# vLLM VRAM Calculator

A static web tool that estimates GPU memory requirements for serving LLMs with
[vLLM](https://github.com/vllm-project/vllm) and tells you how many concurrent
requests fit on your hardware.

Pick a model, a quantization scheme, a context length, and your GPU — the
calculator returns a per-GPU VRAM breakdown (weights, KV cache, activations,
overhead) and the maximum concurrent request count at that context length.

## Run locally

### Option 1 — Docker (recommended)

```bash
docker compose up
```

Then open <http://localhost:8080>. The compose file bind-mounts
`index.html` and `js/` into the container, so any edit you make on disk shows
up on the next browser refresh.

To run the image standalone (without the dev bind mount):

```bash
docker build -t vllm-calculator .
docker run --rm -p 8080:80 vllm-calculator
```

### Option 2 — Python (no install)

```bash
python3 -m http.server 8080
```

### Option 3 — Just open the file

Because the page is plain HTML/JS with no build step, you can also open
`index.html` directly in a browser. Tailwind is loaded via CDN.

## Project layout

```
.
|-- index.html          # UI (Tailwind via CDN, no build step)
|-- js/
|   |-- models.js       # Preset model architectures + GPU presets
|   |-- calculator.js   # VRAM formulas
|   `-- app.js          # Form wiring and rendering
|-- Dockerfile          # nginx:alpine, serves the static files
`-- docker-compose.yml  # Dev compose with bind mount
```

## How the math works

The calculator implements the standard inference VRAM decomposition:

```
total = weights + kv_cache + activations + overhead
```

| Term         | Formula                                              |
| ------------ | ---------------------------------------------------- |
| weights      | `N_params * bytes_per_param`                         |
| kv per token | `2 * num_layers * num_kv_heads * head_dim * bytes_kv`|
| kv cache     | `requests * tokens_per_request * kv_per_token`       |
| activations  | `B * S * (hidden + intermediate) * bytes_act`        |
| overhead     | `0.05 * (w + kv + act) + ~0.8 GB CUDA ctx per GPU`   |

Notes that the implementation gets right:

- **GQA / MHA** — KV cache uses `num_kv_heads`, not `num_heads`. Llama 3.1 70B
  has 8 KV heads (not 64), so the cache is 8x smaller than naive MHA.
- **MLA** (DeepSeek V3, Kimi K2, GLM-5) — sized as what vLLM stores: one latent
  vector of `kv_lora_rank + qk_rope_head_dim` elements per layer and token. For
  DeepSeek V3 that is 69 KB per token. Models with sparse attention (DSA) add
  132 bytes per index layer.
- **Sliding window** (Gemma, gpt-oss, Llama 4) — windowed layers stop growing
  once their window is full; only the full-attention layers scale with context.
- **Hybrid / recurrent** (Qwen3.5, Nemotron 3, Kimi K3) — recurrent layers hold a
  fixed state per request. It is counted twice because vLLM keeps a second copy
  for prefix caching.
- **Pre-quantized releases** (gpt-oss, Kimi K2.6, DeepSeek V4) — the notes show
  the real size of the published checkpoint next to the formula's estimate.
- **Draft and n-gram weights** — MTP/draft heads are left out because vLLM only
  loads them for speculative decoding, and n-gram tables because vLLM keeps them
  in CPU RAM (the notes show how much).
- **MoE** (Mixtral, Qwen3-A3B/A22B, Llama 4) — weights are sized for *all*
  experts since they must live in VRAM; only compute uses the active subset.
- **Attention method** — standard attention pays an `O(N²)` score-matrix term;
  FlashAttention 2/3, xFormers, and PagedAttention are `O(N)`. Switching from
  Standard to FA at long contexts is the difference between "won't fit" and
  "fits comfortably".
- **Tensor parallelism** — splits weights, KV, and activations evenly across
  GPUs and adds a small NCCL workspace per GPU.
- **vLLM `gpu_memory_utilization`** — starts at a cautious 0.9, so the available
  budget is `vram * 0.9`. vLLM 0.36 itself defaults to 0.92, or to the whole GPU
  when its extensible KV cache is on (the default on CUDA and ROCm).

## Adding a new model

Open [`js/models.js`](js/models.js) and append an entry. The fields come
straight from the model's Hugging Face `config.json`:

```js
{
  id: "my-model-7b",
  name: "My Model 7B",
  provider: "Acme",
  parameters: 7e9,
  arch: {
    type: "dense",            // or "moe"
    num_layers: 32,
    hidden_size: 4096,
    num_heads: 32,
    num_kv_heads: 8,          // == num_heads for MHA, smaller for GQA
    head_dim: 128,
    intermediate_size: 14336,
    vocab_size: 128256,
    max_position_embeddings: 32768,
    attention_type: "gqa",    // "mha" | "gqa" | "mla" | "swa" | "hybrid" | ...
  },
}
```

For MoE models add `active_parameters`, `num_experts`, and
`num_experts_per_token`.

Take `parameters` from the safetensors headers, without MTP/draft heads or
n-gram tables. If the release isn't BF16, add
`native: { format: "FP8", bytes: 681.5e9 }`.

If the model doesn't cache K and V for every layer and token, describe its cache
with `arch.cache`, a list of layer groups:

```js
cache: [
  { layers: 12, dim: 1024 },              // elements per token, at the KV dtype
  { layers: 12, dim: 1024, window: 128 }, // keeps only the last 128 tokens
  { layers: 21, bytes: 132 },             // fixed format, in bytes per token
  { layers: 30, state_bytes: 4292608 },   // fixed state per request
]
```

`dim` is `2 * num_kv_heads * head_dim` for ordinary attention and
`kv_lora_rank + qk_rope_head_dim` for MLA.

GPU presets live in the same file. Name the card by the size it is sold as, and
set `vram` to what the device reports (`nvidia-smi`, in GiB) when that is lower:
an L4 is a 24 GB card, but vLLM sees 22.5.

## Reference values used for sanity-checking

| Configuration                     | Calculator | Expected |
| --------------------------------- | ---------- | -------- |
| Llama 3.1 8B FP16 weights         | 14.96 GB   | ~15 GB   |
| Llama 3.1 8B KV / token (FP16)    | 128 KB     | 128 KB   |
| Llama 3.3 70B FP16 weights        | 131.5 GB   | ~131 GB  |
| Llama 3.3 70B KV / token (FP16)   | 320 KB     | 320 KB   |
| Mistral 7B FP16 weights           | 13.5 GB    | ~13.5 GB |
| DeepSeek V3 KV / token (FP16)     | 68.63 KB   | 61 layers * 576 * 2 B |

## Limitations

These are rough estimates. The numbers do not account for:

- chunked-prefill scheduling and CUDA graph capture (small fixed cost)
- activation recomputation in the prefill path
- speculative decoding draft-model overhead
- quantized-KV cache reorder buffers
- sliding-window headroom during prefill: vLLM's startup log reserves the window
  plus the tokens in flight, so it reports lower concurrency for these models
- packed FP8 KV formats on sparse-attention models, which need a little more than
  1 byte per element
- driver / vLLM version-specific allocator behavior

If your real-world OOM is within ~10% of the calculator's prediction, that's
expected. If it's much higher, drop `gpu_memory_utilization` slightly or
shorten `max_model_len`.

## References

- [vLLM PagedAttention design doc](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [vLLM optimization guide](https://docs.vllm.ai/en/stable/configuration/optimization/)
- [Tugaytalha/vllm-vram-calculator](https://github.com/Tugaytalha/vllm-vram-calculator) — formula reference
- [KV Cache Memory Calculation for LLMs](https://lyceum.technology/magazine/kv-cache-memory-calculation-llm/)
- FlashAttention 2 ([Dao 2023](https://arxiv.org/abs/2307.08691)) and FlashAttention 3 ([Shah et al. 2024](https://arxiv.org/abs/2407.08608))

## License

MIT.
