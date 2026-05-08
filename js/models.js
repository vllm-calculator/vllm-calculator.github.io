// Popular LLM model presets with architectures sourced from each model's
// Hugging Face config.json. KV cache memory depends on num_layers,
// num_kv_heads and head_dim, so these matter for the calculation.
const MODEL_PRESETS = [
  // --- Llama 3 family ---
  {
    id: "llama-3.2-1b",
    name: "Llama 3.2 1B",
    provider: "Meta",
    parameters: 1.24e9,
    arch: { type: "dense", num_layers: 16, hidden_size: 2048, num_heads: 32, num_kv_heads: 8, head_dim: 64, intermediate_size: 8192, vocab_size: 128256, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "llama-3.2-3b",
    name: "Llama 3.2 3B",
    provider: "Meta",
    parameters: 3.21e9,
    arch: { type: "dense", num_layers: 28, hidden_size: 3072, num_heads: 24, num_kv_heads: 8, head_dim: 128, intermediate_size: 8192, vocab_size: 128256, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "llama-3.1-8b",
    name: "Llama 3.1 8B",
    provider: "Meta",
    parameters: 8.03e9,
    arch: { type: "dense", num_layers: 32, hidden_size: 4096, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 14336, vocab_size: 128256, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "llama-3.3-70b",
    name: "Llama 3.3 70B",
    provider: "Meta",
    parameters: 70.6e9,
    arch: { type: "dense", num_layers: 80, hidden_size: 8192, num_heads: 64, num_kv_heads: 8, head_dim: 128, intermediate_size: 28672, vocab_size: 128256, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "llama-3.1-405b",
    name: "Llama 3.1 405B",
    provider: "Meta",
    parameters: 405e9,
    arch: { type: "dense", num_layers: 126, hidden_size: 16384, num_heads: 128, num_kv_heads: 8, head_dim: 128, intermediate_size: 53248, vocab_size: 128256, max_position_embeddings: 131072, attention_type: "gqa" },
  },

  // --- Mistral family ---
  {
    id: "mistral-7b-v0.3",
    name: "Mistral 7B v0.3",
    provider: "Mistral",
    parameters: 7.25e9,
    arch: { type: "dense", num_layers: 32, hidden_size: 4096, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 14336, vocab_size: 32768, max_position_embeddings: 32768, attention_type: "gqa" },
  },
  {
    id: "mistral-small-3.1-24b",
    name: "Mistral Small 3.1 24B",
    provider: "Mistral",
    parameters: 23.6e9,
    arch: { type: "dense", num_layers: 40, hidden_size: 5120, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 32768, vocab_size: 131072, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "mixtral-8x7b",
    name: "Mixtral 8x7B (MoE)",
    provider: "Mistral",
    parameters: 46.7e9,
    active_parameters: 12.9e9,
    arch: { type: "moe", num_layers: 32, hidden_size: 4096, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 14336, vocab_size: 32000, max_position_embeddings: 32768, attention_type: "gqa", num_experts: 8, num_experts_per_token: 2 },
  },
  {
    id: "mixtral-8x22b",
    name: "Mixtral 8x22B (MoE)",
    provider: "Mistral",
    parameters: 141e9,
    active_parameters: 39e9,
    arch: { type: "moe", num_layers: 56, hidden_size: 6144, num_heads: 48, num_kv_heads: 8, head_dim: 128, intermediate_size: 16384, vocab_size: 32768, max_position_embeddings: 65536, attention_type: "gqa", num_experts: 8, num_experts_per_token: 2 },
  },

  // --- Qwen 2.5 family ---
  {
    id: "qwen2.5-0.5b",
    name: "Qwen 2.5 0.5B",
    provider: "Alibaba",
    parameters: 0.494e9,
    arch: { type: "dense", num_layers: 24, hidden_size: 896, num_heads: 14, num_kv_heads: 2, head_dim: 64, intermediate_size: 4864, vocab_size: 151936, max_position_embeddings: 32768, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-1.5b",
    name: "Qwen 2.5 1.5B",
    provider: "Alibaba",
    parameters: 1.54e9,
    arch: { type: "dense", num_layers: 28, hidden_size: 1536, num_heads: 12, num_kv_heads: 2, head_dim: 128, intermediate_size: 8960, vocab_size: 151936, max_position_embeddings: 32768, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-3b",
    name: "Qwen 2.5 3B",
    provider: "Alibaba",
    parameters: 3.09e9,
    arch: { type: "dense", num_layers: 36, hidden_size: 2048, num_heads: 16, num_kv_heads: 2, head_dim: 128, intermediate_size: 11008, vocab_size: 151936, max_position_embeddings: 32768, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-7b",
    name: "Qwen 2.5 7B",
    provider: "Alibaba",
    parameters: 7.62e9,
    arch: { type: "dense", num_layers: 28, hidden_size: 3584, num_heads: 28, num_kv_heads: 4, head_dim: 128, intermediate_size: 18944, vocab_size: 152064, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-14b",
    name: "Qwen 2.5 14B",
    provider: "Alibaba",
    parameters: 14.7e9,
    arch: { type: "dense", num_layers: 48, hidden_size: 5120, num_heads: 40, num_kv_heads: 8, head_dim: 128, intermediate_size: 13824, vocab_size: 152064, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-32b",
    name: "Qwen 2.5 32B",
    provider: "Alibaba",
    parameters: 32.5e9,
    arch: { type: "dense", num_layers: 64, hidden_size: 5120, num_heads: 40, num_kv_heads: 8, head_dim: 128, intermediate_size: 27648, vocab_size: 152064, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "qwen2.5-72b",
    name: "Qwen 2.5 72B",
    provider: "Alibaba",
    parameters: 72.7e9,
    arch: { type: "dense", num_layers: 80, hidden_size: 8192, num_heads: 64, num_kv_heads: 8, head_dim: 128, intermediate_size: 29568, vocab_size: 152064, max_position_embeddings: 131072, attention_type: "gqa" },
  },

  // --- Qwen 3 family ---
  {
    id: "qwen3-0.6b",
    name: "Qwen 3 0.6B",
    provider: "Alibaba",
    parameters: 0.6e9,
    arch: { type: "dense", num_layers: 28, hidden_size: 1024, num_heads: 16, num_kv_heads: 8, head_dim: 128, intermediate_size: 3072, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-1.7b",
    name: "Qwen 3 1.7B",
    provider: "Alibaba",
    parameters: 1.72e9,
    arch: { type: "dense", num_layers: 28, hidden_size: 2048, num_heads: 16, num_kv_heads: 8, head_dim: 128, intermediate_size: 6144, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-4b",
    name: "Qwen 3 4B",
    provider: "Alibaba",
    parameters: 4.02e9,
    arch: { type: "dense", num_layers: 36, hidden_size: 2560, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 9728, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-8b",
    name: "Qwen 3 8B",
    provider: "Alibaba",
    parameters: 8.19e9,
    arch: { type: "dense", num_layers: 36, hidden_size: 4096, num_heads: 32, num_kv_heads: 8, head_dim: 128, intermediate_size: 12288, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-14b",
    name: "Qwen 3 14B",
    provider: "Alibaba",
    parameters: 14.8e9,
    arch: { type: "dense", num_layers: 40, hidden_size: 5120, num_heads: 40, num_kv_heads: 8, head_dim: 128, intermediate_size: 17408, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-32b",
    name: "Qwen 3 32B",
    provider: "Alibaba",
    parameters: 32.8e9,
    arch: { type: "dense", num_layers: 64, hidden_size: 5120, num_heads: 64, num_kv_heads: 8, head_dim: 128, intermediate_size: 25600, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-30b-a3b",
    name: "Qwen 3 30B-A3B (MoE)",
    provider: "Alibaba",
    parameters: 30.5e9,
    active_parameters: 3.3e9,
    arch: { type: "moe", num_layers: 48, hidden_size: 2048, num_heads: 32, num_kv_heads: 4, head_dim: 128, intermediate_size: 6144, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa", num_experts: 128, num_experts_per_token: 8 },
  },
  {
    id: "qwen3-235b-a22b",
    name: "Qwen 3 235B-A22B (MoE)",
    provider: "Alibaba",
    parameters: 235e9,
    active_parameters: 22e9,
    arch: { type: "moe", num_layers: 94, hidden_size: 4096, num_heads: 64, num_kv_heads: 4, head_dim: 128, intermediate_size: 12288, vocab_size: 151936, max_position_embeddings: 40960, attention_type: "gqa", num_experts: 128, num_experts_per_token: 8 },
  },
  {
    id: "qwq-32b",
    name: "QwQ 32B (reasoning)",
    provider: "Alibaba",
    parameters: 32.5e9,
    arch: { type: "dense", num_layers: 64, hidden_size: 5120, num_heads: 40, num_kv_heads: 8, head_dim: 128, intermediate_size: 27648, vocab_size: 152064, max_position_embeddings: 40960, attention_type: "gqa" },
  },
  {
    id: "qwen3-coder-30b-a3b",
    name: "Qwen 3 Coder 30B-A3B (MoE)",
    provider: "Alibaba",
    parameters: 30.5e9,
    active_parameters: 3.3e9,
    arch: { type: "moe", num_layers: 48, hidden_size: 2048, num_heads: 32, num_kv_heads: 4, head_dim: 128, intermediate_size: 6144, vocab_size: 151936, max_position_embeddings: 262144, attention_type: "gqa", num_experts: 128, num_experts_per_token: 8 },
  },
  {
    id: "qwen3-coder-480b-a35b",
    name: "Qwen 3 Coder 480B-A35B (MoE)",
    provider: "Alibaba",
    parameters: 480e9,
    active_parameters: 35e9,
    arch: { type: "moe", num_layers: 62, hidden_size: 6144, num_heads: 96, num_kv_heads: 8, head_dim: 128, intermediate_size: 8192, vocab_size: 151936, max_position_embeddings: 262144, attention_type: "gqa", num_experts: 160, num_experts_per_token: 8 },
  },
  {
    id: "qwen3-next-80b-a3b",
    name: "Qwen 3 Next 80B-A3B (hybrid)",
    provider: "Alibaba",
    parameters: 80e9,
    active_parameters: 3e9,
    // Qwen3-Next interleaves linear (Mamba-style) attention with full attention
    // every 4 layers. Only the 12 full-attention layers contribute to the KV
    // cache; linear-attention layers carry a small recurrent state instead.
    arch: { type: "moe", num_layers: 48, kv_layers: 12, hidden_size: 2048, num_heads: 16, num_kv_heads: 2, head_dim: 256, intermediate_size: 5120, vocab_size: 151936, max_position_embeddings: 262144, attention_type: "hybrid", num_experts: 512, num_experts_per_token: 10 },
  },

  // --- Qwen 3.5 family (hybrid: 1/4 layers are full attention) ---
  {
    id: "qwen3.5-2b",
    name: "Qwen 3.5 2B (hybrid)",
    provider: "Alibaba",
    parameters: 2.0e9,
    arch: { type: "dense", num_layers: 24, kv_layers: 6, hidden_size: 2048, num_heads: 8, num_kv_heads: 2, head_dim: 256, intermediate_size: 6144, vocab_size: 248320, max_position_embeddings: 262144, attention_type: "hybrid" },
  },
  {
    id: "qwen3.5-4b",
    name: "Qwen 3.5 4B (hybrid)",
    provider: "Alibaba",
    parameters: 4.36e9,
    arch: { type: "dense", num_layers: 32, kv_layers: 8, hidden_size: 2560, num_heads: 16, num_kv_heads: 4, head_dim: 256, intermediate_size: 9216, vocab_size: 248320, max_position_embeddings: 262144, attention_type: "hybrid" },
  },
  {
    id: "qwen3.5-27b",
    name: "Qwen 3.5 27B (hybrid)",
    provider: "Alibaba",
    parameters: 27.4e9,
    arch: { type: "dense", num_layers: 64, kv_layers: 16, hidden_size: 5120, num_heads: 24, num_kv_heads: 4, head_dim: 256, intermediate_size: 17408, vocab_size: 248320, max_position_embeddings: 262144, attention_type: "hybrid" },
  },

  // --- DeepSeek family ---
  {
    id: "deepseek-r1",
    name: "DeepSeek R1 (MoE, reasoning)",
    provider: "DeepSeek",
    parameters: 671e9,
    active_parameters: 37e9,
    arch: { type: "moe", num_layers: 61, hidden_size: 7168, num_heads: 128, num_kv_heads: 128, head_dim: 56, intermediate_size: 18432, vocab_size: 129280, max_position_embeddings: 163840, attention_type: "mla", num_experts: 256, num_experts_per_token: 8 },
  },
  {
    id: "deepseek-v3",
    name: "DeepSeek V3 (MoE)",
    provider: "DeepSeek",
    parameters: 671e9,
    active_parameters: 37e9,
    arch: { type: "moe", num_layers: 61, hidden_size: 7168, num_heads: 128, num_kv_heads: 128, head_dim: 56, intermediate_size: 18432, vocab_size: 129280, max_position_embeddings: 163840, attention_type: "mla", num_experts: 256, num_experts_per_token: 8 },
  },
  {
    id: "deepseek-v3.1",
    name: "DeepSeek V3.1 (MoE, hybrid)",
    provider: "DeepSeek",
    parameters: 671e9,
    active_parameters: 37e9,
    arch: { type: "moe", num_layers: 61, hidden_size: 7168, num_heads: 128, num_kv_heads: 128, head_dim: 56, intermediate_size: 18432, vocab_size: 129280, max_position_embeddings: 163840, attention_type: "mla", num_experts: 256, num_experts_per_token: 8 },
  },
  {
    id: "deepseek-v3.2-exp",
    name: "DeepSeek V3.2-Exp (MoE, DSA)",
    provider: "DeepSeek",
    parameters: 671e9,
    active_parameters: 37e9,
    arch: { type: "moe", num_layers: 61, hidden_size: 7168, num_heads: 128, num_kv_heads: 128, head_dim: 56, intermediate_size: 18432, vocab_size: 129280, max_position_embeddings: 163840, attention_type: "mla", num_experts: 256, num_experts_per_token: 8 },
  },
  {
    id: "deepseek-coder-v2",
    name: "DeepSeek Coder V2 (MoE)",
    provider: "DeepSeek",
    parameters: 236e9,
    active_parameters: 21e9,
    arch: { type: "moe", num_layers: 60, hidden_size: 5120, num_heads: 128, num_kv_heads: 128, head_dim: 64, intermediate_size: 12288, vocab_size: 102400, max_position_embeddings: 163840, attention_type: "mla", num_experts: 160, num_experts_per_token: 6 },
  },

  // --- Gemma family ---
  {
    id: "gemma-2-2b",
    name: "Gemma 2 2B",
    provider: "Google",
    parameters: 2.61e9,
    arch: { type: "dense", num_layers: 26, hidden_size: 2304, num_heads: 8, num_kv_heads: 4, head_dim: 256, intermediate_size: 9216, vocab_size: 256000, max_position_embeddings: 8192, attention_type: "gqa" },
  },
  {
    id: "gemma-2-9b",
    name: "Gemma 2 9B",
    provider: "Google",
    parameters: 9.24e9,
    arch: { type: "dense", num_layers: 42, hidden_size: 3584, num_heads: 16, num_kv_heads: 8, head_dim: 256, intermediate_size: 14336, vocab_size: 256000, max_position_embeddings: 8192, attention_type: "gqa" },
  },
  {
    id: "gemma-2-27b",
    name: "Gemma 2 27B",
    provider: "Google",
    parameters: 27.2e9,
    arch: { type: "dense", num_layers: 46, hidden_size: 4608, num_heads: 32, num_kv_heads: 16, head_dim: 128, intermediate_size: 36864, vocab_size: 256000, max_position_embeddings: 8192, attention_type: "gqa" },
  },
  {
    id: "gemma-3-4b",
    name: "Gemma 3 4B",
    provider: "Google",
    parameters: 4.3e9,
    arch: { type: "dense", num_layers: 34, hidden_size: 2560, num_heads: 8, num_kv_heads: 4, head_dim: 256, intermediate_size: 10240, vocab_size: 262144, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "gemma-3-12b",
    name: "Gemma 3 12B",
    provider: "Google",
    parameters: 12.2e9,
    arch: { type: "dense", num_layers: 48, hidden_size: 3840, num_heads: 16, num_kv_heads: 8, head_dim: 256, intermediate_size: 15360, vocab_size: 262144, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "gemma-3-27b",
    name: "Gemma 3 27B",
    provider: "Google",
    parameters: 27.4e9,
    arch: { type: "dense", num_layers: 62, hidden_size: 5376, num_heads: 32, num_kv_heads: 16, head_dim: 128, intermediate_size: 21504, vocab_size: 262144, max_position_embeddings: 131072, attention_type: "gqa" },
  },

  // --- Phi family ---
  {
    id: "phi-3-mini",
    name: "Phi-3 Mini (3.8B)",
    provider: "Microsoft",
    parameters: 3.82e9,
    arch: { type: "dense", num_layers: 32, hidden_size: 3072, num_heads: 32, num_kv_heads: 32, head_dim: 96, intermediate_size: 8192, vocab_size: 32064, max_position_embeddings: 131072, attention_type: "mha" },
  },
  {
    id: "phi-3-medium",
    name: "Phi-3 Medium (14B)",
    provider: "Microsoft",
    parameters: 14.0e9,
    arch: { type: "dense", num_layers: 40, hidden_size: 5120, num_heads: 40, num_kv_heads: 10, head_dim: 128, intermediate_size: 17920, vocab_size: 32064, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "phi-4",
    name: "Phi-4 (14B)",
    provider: "Microsoft",
    parameters: 14.7e9,
    arch: { type: "dense", num_layers: 40, hidden_size: 5120, num_heads: 40, num_kv_heads: 10, head_dim: 128, intermediate_size: 17920, vocab_size: 100352, max_position_embeddings: 16384, attention_type: "gqa" },
  },

  // --- Yi / GLM ---
  {
    id: "yi-1.5-34b",
    name: "Yi 1.5 34B",
    provider: "01.AI",
    parameters: 34.4e9,
    arch: { type: "dense", num_layers: 60, hidden_size: 7168, num_heads: 56, num_kv_heads: 8, head_dim: 128, intermediate_size: 20480, vocab_size: 64000, max_position_embeddings: 32768, attention_type: "gqa" },
  },
  {
    id: "glm-4-9b",
    name: "GLM-4 9B",
    provider: "Z.AI (Zhipu)",
    parameters: 9.4e9,
    arch: { type: "dense", num_layers: 40, hidden_size: 4096, num_heads: 32, num_kv_heads: 2, head_dim: 128, intermediate_size: 13696, vocab_size: 151552, max_position_embeddings: 131072, attention_type: "gqa" },
  },
  {
    id: "glm-4.5-air",
    name: "GLM-4.5 Air 106B-A12B (MoE)",
    provider: "Z.AI (Zhipu)",
    parameters: 106e9,
    active_parameters: 12e9,
    arch: { type: "moe", num_layers: 46, hidden_size: 4096, num_heads: 96, num_kv_heads: 8, head_dim: 128, intermediate_size: 10944, vocab_size: 151552, max_position_embeddings: 131072, attention_type: "gqa", num_experts: 128, num_experts_per_token: 8 },
  },
  {
    id: "glm-4.5",
    name: "GLM-4.5 355B-A32B (MoE)",
    provider: "Z.AI (Zhipu)",
    parameters: 355e9,
    active_parameters: 32e9,
    arch: { type: "moe", num_layers: 92, hidden_size: 5120, num_heads: 96, num_kv_heads: 8, head_dim: 128, intermediate_size: 12288, vocab_size: 151552, max_position_embeddings: 131072, attention_type: "gqa", num_experts: 160, num_experts_per_token: 8 },
  },
  {
    id: "glm-4.6",
    name: "GLM-4.6 357B-A32B (MoE)",
    provider: "Z.AI (Zhipu)",
    parameters: 357e9,
    active_parameters: 32e9,
    arch: { type: "moe", num_layers: 92, hidden_size: 5120, num_heads: 96, num_kv_heads: 8, head_dim: 128, intermediate_size: 12288, vocab_size: 151552, max_position_embeddings: 202752, attention_type: "gqa", num_experts: 160, num_experts_per_token: 8 },
  },
];

// GPU presets with VRAM in GB. Grouped via the `tier` field so the dropdown
// can show optgroups; values are NVIDIA's published spec (or memory advertised
// by the vendor for AMD/Apple).
const GPU_PRESETS = [
  // --- NVIDIA Consumer: Ampere (RTX 30) ---
  { id: "rtx-3060-12", name: "RTX 3060 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-3070", name: "RTX 3070 8GB", vram: 8, tier: "NVIDIA Consumer" },
  { id: "rtx-3080-10", name: "RTX 3080 10GB", vram: 10, tier: "NVIDIA Consumer" },
  { id: "rtx-3080-12", name: "RTX 3080 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-3080-ti", name: "RTX 3080 Ti 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-3090", name: "RTX 3090 24GB", vram: 24, tier: "NVIDIA Consumer" },
  { id: "rtx-3090-ti", name: "RTX 3090 Ti 24GB", vram: 24, tier: "NVIDIA Consumer" },

  // --- NVIDIA Consumer: Ada (RTX 40) ---
  { id: "rtx-4060", name: "RTX 4060 8GB", vram: 8, tier: "NVIDIA Consumer" },
  { id: "rtx-4060-ti-8", name: "RTX 4060 Ti 8GB", vram: 8, tier: "NVIDIA Consumer" },
  { id: "rtx-4060-ti", name: "RTX 4060 Ti 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-4070", name: "RTX 4070 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-4070-super", name: "RTX 4070 Super 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-4070-ti", name: "RTX 4070 Ti 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-4070-ti-super", name: "RTX 4070 Ti Super 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-4080", name: "RTX 4080 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-4080-super", name: "RTX 4080 Super 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-4090", name: "RTX 4090 24GB", vram: 24, tier: "NVIDIA Consumer" },

  // --- NVIDIA Consumer: Blackwell (RTX 50) ---
  { id: "rtx-5060-ti", name: "RTX 5060 Ti 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-5070", name: "RTX 5070 12GB", vram: 12, tier: "NVIDIA Consumer" },
  { id: "rtx-5070-ti", name: "RTX 5070 Ti 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-5080", name: "RTX 5080 16GB", vram: 16, tier: "NVIDIA Consumer" },
  { id: "rtx-5090", name: "RTX 5090 32GB", vram: 32, tier: "NVIDIA Consumer" },

  // --- NVIDIA Workstation (Ampere / Ada professional) ---
  { id: "rtx-a4000", name: "RTX A4000 16GB", vram: 16, tier: "NVIDIA Workstation" },
  { id: "rtx-a4500", name: "RTX A4500 20GB", vram: 20, tier: "NVIDIA Workstation" },
  { id: "rtx-a5000", name: "RTX A5000 24GB", vram: 24, tier: "NVIDIA Workstation" },
  { id: "rtx-a5500", name: "RTX A5500 24GB", vram: 24, tier: "NVIDIA Workstation" },
  { id: "rtx-a6000", name: "RTX A6000 48GB", vram: 48, tier: "NVIDIA Workstation" },
  { id: "rtx-4000-ada", name: "RTX 4000 Ada 20GB", vram: 20, tier: "NVIDIA Workstation" },
  { id: "rtx-4500-ada", name: "RTX 4500 Ada 24GB", vram: 24, tier: "NVIDIA Workstation" },
  { id: "rtx-5000-ada", name: "RTX 5000 Ada 32GB", vram: 32, tier: "NVIDIA Workstation" },
  { id: "rtx-6000-ada", name: "RTX 6000 Ada 48GB", vram: 48, tier: "NVIDIA Workstation" },
  { id: "rtx-pro-6000-blackwell", name: "RTX Pro 6000 Blackwell 96GB", vram: 96, tier: "NVIDIA Workstation" },

  // --- NVIDIA Datacenter / Cloud ---
  { id: "t4", name: "Tesla T4 16GB", vram: 16, tier: "NVIDIA Datacenter" },
  { id: "v100-16", name: "Tesla V100 16GB", vram: 16, tier: "NVIDIA Datacenter" },
  { id: "v100-32", name: "Tesla V100 32GB", vram: 32, tier: "NVIDIA Datacenter" },
  { id: "a10", name: "A10 24GB", vram: 24, tier: "NVIDIA Datacenter" },
  { id: "a10g", name: "A10G 24GB", vram: 24, tier: "NVIDIA Datacenter" },
  { id: "a30", name: "A30 24GB", vram: 24, tier: "NVIDIA Datacenter" },
  { id: "a40", name: "A40 48GB", vram: 48, tier: "NVIDIA Datacenter" },
  { id: "a100-40", name: "A100 40GB", vram: 40, tier: "NVIDIA Datacenter" },
  { id: "a100-80", name: "A100 80GB", vram: 80, tier: "NVIDIA Datacenter" },
  { id: "l4", name: "L4 24GB", vram: 24, tier: "NVIDIA Datacenter" },
  { id: "l40", name: "L40 48GB", vram: 48, tier: "NVIDIA Datacenter" },
  { id: "l40s", name: "L40S 48GB", vram: 48, tier: "NVIDIA Datacenter" },
  { id: "h100-pcie", name: "H100 PCIe 80GB", vram: 80, tier: "NVIDIA Datacenter" },
  { id: "h100-sxm", name: "H100 SXM 80GB", vram: 80, tier: "NVIDIA Datacenter" },
  { id: "h100-nvl", name: "H100 NVL 94GB", vram: 94, tier: "NVIDIA Datacenter" },
  { id: "h200", name: "H200 141GB", vram: 141, tier: "NVIDIA Datacenter" },
  { id: "h200-nvl", name: "H200 NVL 141GB", vram: 141, tier: "NVIDIA Datacenter" },
  { id: "gh200-96", name: "GH200 (96GB HBM3)", vram: 96, tier: "NVIDIA Datacenter" },
  { id: "gh200-144", name: "GH200 (144GB HBM3e)", vram: 144, tier: "NVIDIA Datacenter" },
  { id: "b100", name: "B100 192GB", vram: 192, tier: "NVIDIA Datacenter" },
  { id: "b200", name: "B200 192GB", vram: 192, tier: "NVIDIA Datacenter" },
  { id: "gb200", name: "GB200 (per-GPU 192GB)", vram: 192, tier: "NVIDIA Datacenter" },

  // --- NVIDIA Edge / Other ---
  { id: "jetson-orin-32", name: "Jetson AGX Orin 32GB", vram: 32, tier: "NVIDIA Edge" },
  { id: "jetson-orin-64", name: "Jetson AGX Orin 64GB", vram: 64, tier: "NVIDIA Edge" },
  { id: "dgx-spark", name: "DGX Spark 128GB (UMA)", vram: 128, tier: "NVIDIA Edge" },

  // --- AMD ---
  { id: "mi210", name: "AMD MI210 64GB", vram: 64, tier: "AMD" },
  { id: "mi250", name: "AMD MI250 128GB", vram: 128, tier: "AMD" },
  { id: "mi300x", name: "AMD MI300X 192GB", vram: 192, tier: "AMD" },
  { id: "mi325x", name: "AMD MI325X 256GB", vram: 256, tier: "AMD" },

  // --- Apple Silicon (unified memory) ---
  { id: "apple-m3-max-128", name: "Apple M3 Max 128GB (UMA)", vram: 96, tier: "Apple Silicon" },
  { id: "apple-m4-max-128", name: "Apple M4 Max 128GB (UMA)", vram: 96, tier: "Apple Silicon" },
  { id: "apple-m3-ultra-512", name: "Apple M3 Ultra 512GB (UMA)", vram: 384, tier: "Apple Silicon" },
];
