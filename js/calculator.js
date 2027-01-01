// VRAM calculator for vLLM-style serving.
//
// Formulas (NVIDIA / vLLM references):
//   weights        = N_params * bytes_per_param
//   kv_per_token   = 2 * num_layers * num_kv_heads * head_dim * bytes_per_kv
//                    (MLA, sliding-window and hybrid models: see arch.cache)
//   kv_total       = concurrent_requests * kv_per_request(context_length)
//   activations    ~ batch * seq * (hidden + intermediate) * bytes_act
//                    (with attention-method dependent extra term)
//   overhead       ~ 5% of (weights + kv + activations) + ~1 GB CUDA context
//   total          = weights + kv + activations + overhead

const BYTES_PER_GB = 1024 ** 3;

const QUANT_BYTES = {
  fp32: 4.0,
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  int8: 1.0,
  int4: 0.5,
  awq: 0.5,
  gptq: 0.5,
  gguf_q4: 0.5,
  gguf_q8: 1.0,
};

const KV_BYTES = {
  fp32: 4.0,
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  int8: 1.0,
};

// Attention method controls how much extra activation memory the attention
// kernel needs to materialise the score matrix. Standard attention stores
// the full N x N matrix; FlashAttention computes it in tiles so the extra
// term is O(N) instead of O(N^2). xFormers memory-efficient attention is
// in between.
const ATTENTION_METHODS = {
  standard: {
    label: "Standard attention",
    description: "Materialises the full attention score matrix (O(N²) memory). Avoid for long contexts.",
    score_matrix_factor: 1.0,
    activation_overhead: 1.15,
  },
  flash2: {
    label: "FlashAttention 2",
    description: "Tiled, recompute-in-SRAM kernel; activations are O(N). The vLLM default on Ampere/Ada/Hopper.",
    score_matrix_factor: 0.0,
    activation_overhead: 1.0,
  },
  flash3: {
    label: "FlashAttention 3",
    description: "Hopper/H100-only rewrite of FA2 with FP8 support. Same memory profile as FA2.",
    score_matrix_factor: 0.0,
    activation_overhead: 1.0,
  },
  xformers: {
    label: "xFormers memory-efficient",
    description: "Online softmax kernel similar to FA1. Activations are O(N) but with a small extra workspace.",
    score_matrix_factor: 0.0,
    activation_overhead: 1.05,
  },
  paged: {
    label: "PagedAttention (vLLM native)",
    description: "Block-based KV cache (default in vLLM). Adds ~3% memory bookkeeping but eliminates fragmentation.",
    score_matrix_factor: 0.0,
    activation_overhead: 1.03,
  },
};

function weightMemoryGB(numParameters, quant) {
  const bytesPerParam = QUANT_BYTES[quant];
  return (numParameters * bytesPerParam) / BYTES_PER_GB;
}

// Cache layout as groups of layers; the fields are documented in models.js.
// Models without an explicit layout store K and V for every layer and token.
function kvLayout(arch) {
  return arch.cache || [{ layers: arch.num_layers, dim: 2 * arch.num_kv_heads * arch.head_dim }];
}

// Cache held by one running request with `tokens` tokens. Sliding-window
// layers stop growing at their window; recurrent state never grows.
function kvPerRequestBytes(arch, kvQuant, tokens) {
  let total = 0;
  for (const group of kvLayout(arch)) {
    if (group.state_bytes) {
      total += group.layers * group.state_bytes;
    } else {
      const perToken = group.bytes || group.dim * KV_BYTES[kvQuant];
      total += group.layers * perToken * Math.min(tokens, group.window || Infinity);
    }
  }
  return total;
}

// Cache growth per additional token once every sliding window is full.
function kvCachePerTokenBytes(arch, kvQuant) {
  const growing = kvLayout(arch).filter((group) => !group.window && !group.state_bytes);
  return kvPerRequestBytes({ cache: growing }, kvQuant, 1);
}

function activationMemoryGB(arch, batch, seqLen, weightQuant, attentionMethod) {
  const actBytes = weightQuant === "fp32" ? 4.0 : 2.0;
  const method = ATTENTION_METHODS[attentionMethod] || ATTENTION_METHODS.flash2;

  // Q, K, V, O projections + FFN intermediate, kept for the active layer plus
  // a small pipeline buffer (~2 layers worth in inference).
  const proj = batch * seqLen * arch.hidden_size * 4 * actBytes;
  const ffn = batch * seqLen * arch.intermediate_size * actBytes;
  const baseLayerBytes = (proj + ffn) * 2;

  // Score-matrix term — only paid by standard attention.
  const scoreBytes =
    method.score_matrix_factor *
    batch *
    arch.num_heads *
    seqLen *
    seqLen *
    actBytes;

  const totalBytes = (baseLayerBytes + scoreBytes) * method.activation_overhead;
  return totalBytes / BYTES_PER_GB;
}

function overheadGB(weightsGB, kvGB, actGB, numGPUs, weightQuant) {
  // Calibrated against vLLM 0.21+ runs. The observed fixed cost on a 16 GB
  // card running a 4 B AWQ model with FA2 is ~6 GB once the engine settles;
  // CUDA context, allocator fragmentation, retained warmup buffers, NCCL
  // workspaces and cuBLAS handles all add up. We model it as:
  //   - 8% of (weights + kv + act) — proportional fragmentation/workspaces
  //   - +1.5 GB per GPU base (CUDA context + cuBLAS/cuDNN handles)
  //   - +0.9 GB for AWQ (larger dequant workspace + scale/zero-point buffers)
  //   - +0.5 GB for GPTQ/INT4/GGUF Q4 (dequant workspace)
  //   - +0.07 GB for CUDA graph capture (vLLM 0.21+ default)
  const pct = 0.08 * (weightsGB + kvGB + actGB);
  const base = 2.0 * numGPUs;
  const dequant = weightQuant === "awq" ? 0.9
    : ["gptq", "int4", "gguf_q4"].includes(weightQuant) ? 0.5 : 0;
  const cudaGraph = 0.07;
  return pct + base + dequant + cudaGraph;
}

// Compute everything for a given configuration.
function calculateVRAM(config) {
  const {
    parameters,
    arch,
    weightQuant,
    kvQuant,
    contextLength,
    attentionMethod,
    numGPUs,
    concurrentRequests,
    activeParameters,
  } = config;

  const effectiveParams = activeParameters && arch.type === "moe" ? parameters : parameters;
  // Note: even MoE models load all expert weights into VRAM; only compute uses
  // the active subset. So weight memory uses total parameters.
  const weightsGB = weightMemoryGB(effectiveParams, weightQuant);

  const kvPerTokenBytes = kvCachePerTokenBytes(arch, kvQuant);
  const totalTokens = concurrentRequests * contextLength;
  const kvGB = (concurrentRequests * kvPerRequestBytes(arch, kvQuant, contextLength)) / BYTES_PER_GB;

  // Activations are computed per request; in continuous batching only a small
  // working set is live at once. We size for a single forward pass at the
  // largest sequence length.
  const actGB = activationMemoryGB(arch, 1, contextLength, weightQuant, attentionMethod);

  const ovGB = overheadGB(weightsGB, kvGB, actGB, numGPUs, weightQuant);

  // Tensor parallelism splits weights, KV cache and activations evenly. The
  // CUDA context cost is already per-GPU in overheadGB.
  const tp = Math.max(1, numGPUs);
  const perGPU = {
    weights: weightsGB / tp,
    kv: kvGB / tp,
    activations: actGB / tp,
    overhead: ovGB / tp + (tp > 1 ? 0.3 : 0), // small NCCL workspace bump
  };
  perGPU.total = perGPU.weights + perGPU.kv + perGPU.activations + perGPU.overhead;

  return {
    weightsGB,
    kvGB,
    actGB,
    overheadGB: ovGB,
    totalGB: weightsGB + kvGB + actGB + ovGB,
    kvPerTokenBytes,
    totalTokens,
    perGPU,
  };
}

// Given an available VRAM budget (per GPU), compute the largest concurrent
// request count that still fits at the given context length. Returns 0 when
// even a single request does not fit.
function maxConcurrentRequests(config, availableVRAMGB) {
  const tp = Math.max(1, config.numGPUs);
  // Build a baseline (1 request) and isolate the per-request KV cost.
  const single = calculateVRAM({ ...config, concurrentRequests: 1 });
  const fixedPerGPU = single.perGPU.weights + single.perGPU.activations + single.perGPU.overhead;
  const budgetPerGPU = availableVRAMGB - fixedPerGPU;
  if (budgetPerGPU <= 0) return 0;

  const kvPerRequestGB = single.perGPU.kv;
  if (kvPerRequestGB <= 0) return 0;

  // vLLM's PagedAttention allocates KV in fixed-size blocks (default 16 tokens)
  // and the scheduler keeps a small watermark of reserved blocks to avoid
  // stalling prefill. Empirically this costs ~14% of the theoretical max.
  const BLOCK_EFFICIENCY = 0.86;
  return Math.max(0, Math.floor((budgetPerGPU / kvPerRequestGB) * BLOCK_EFFICIENCY));
}

// Pretty-print a number of bytes as a human-readable string.
function formatGB(value) {
  if (value >= 100) return value.toFixed(0) + " GB";
  if (value >= 10) return value.toFixed(1) + " GB";
  return value.toFixed(2) + " GB";
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  if (bytes >= 1024) return (bytes / 1024).toFixed(2) + " KB";
  return bytes.toFixed(0) + " B";
}

function formatParams(n) {
  if (n >= 1e12) return (n / 1e12).toFixed(2) + "T";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(0) + "M";
  return n.toString();
}
