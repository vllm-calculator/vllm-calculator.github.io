// Wire up the form to the calculator and update the result panel on every
// input change.

const $ = (id) => document.getElementById(id);

function populateSelects() {
  // Group models by provider for a tidier dropdown.
  const select = $("model-select");
  const byProvider = {};
  for (const m of MODEL_PRESETS) {
    (byProvider[m.provider] ||= []).push(m);
  }
  for (const provider of Object.keys(byProvider)) {
    const group = document.createElement("optgroup");
    group.label = provider;
    for (const m of byProvider[provider]) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.name}  ·  ${formatParams(m.parameters)} params`;
      group.appendChild(opt);
    }
    select.appendChild(group);
  }
  // Default to Llama 3.1 8B — most folks' starting point.
  select.value = "llama-3.1-8b";

  const gpuSel = $("gpu-select");
  const byTier = {};
  for (const g of GPU_PRESETS) {
    (byTier[g.tier || "Other"] ||= []).push(g);
  }
  for (const tier of Object.keys(byTier)) {
    const group = document.createElement("optgroup");
    group.label = tier;
    for (const g of byTier[tier]) {
      const opt = document.createElement("option");
      opt.value = g.id;
      opt.textContent = g.name;
      opt.dataset.vram = g.vram;
      group.appendChild(opt);
    }
    gpuSel.appendChild(group);
  }
  gpuSel.value = "rtx-4090";
}

function getActiveModel() {
  if ($("custom-model").checked) {
    const params = parseFloat($("custom-params").value);
    const layers = parseInt($("custom-layers").value, 10);
    const hidden = parseInt($("custom-hidden").value, 10);
    const heads = parseInt($("custom-heads").value, 10);
    const kvHeads = parseInt($("custom-kv-heads").value, 10);
    const headDim = parseInt($("custom-head-dim").value, 10);
    const inter = parseInt($("custom-intermediate").value, 10);
    const vocab = parseInt($("custom-vocab").value, 10);
    return {
      id: "custom",
      name: "Custom model",
      provider: "Custom",
      parameters: params,
      arch: {
        type: "dense",
        num_layers: layers,
        hidden_size: hidden,
        num_heads: heads,
        num_kv_heads: kvHeads,
        head_dim: headDim,
        intermediate_size: inter,
        vocab_size: vocab,
        max_position_embeddings: 131072,
        attention_type: heads === kvHeads ? "mha" : "gqa",
      },
    };
  }
  const id = $("model-select").value;
  return MODEL_PRESETS.find((m) => m.id === id);
}

function setStatusPill(el, kind, label) {
  el.className = "pill";
  el.classList.add(`pill-${kind}`);
  el.textContent = label;
}

function update() {
  const model = getActiveModel();
  if (!model) return;

  const weightQuant = $("weight-quant").value;
  const kvQuant = $("kv-quant").value;
  const contextLength = Math.max(128, parseInt($("context-length").value, 10) || 4096);
  const attentionMethod = $("attention").value;
  const numGPUs = Math.max(1, parseInt($("num-gpus").value, 10) || 1);
  const vram = Math.max(1, parseFloat($("vram").value) || 1);
  const util = Math.min(0.98, Math.max(0.5, parseFloat($("util").value) || 0.9));

  // Show model + attention helper text.
  $("model-help").textContent = model.id === "custom"
    ? `Custom · ${formatParams(model.parameters)} params · L=${model.arch.num_layers}, h=${model.arch.hidden_size}`
    : `${model.provider} · ${formatParams(model.parameters)} params · L=${model.arch.num_layers}, n_kv=${model.arch.num_kv_heads}, d_h=${model.arch.head_dim} · ${model.arch.attention_type.toUpperCase()}`;
  $("attention-help").textContent = ATTENTION_METHODS[attentionMethod].description;
  $("context-help").textContent =
    contextLength > model.arch.max_position_embeddings && model.id !== "custom"
      ? `⚠ exceeds model max (${model.arch.max_position_embeddings.toLocaleString()})`
      : `Per-request sequence length (input + output).`;

  const baseConfig = {
    parameters: model.parameters,
    activeParameters: model.active_parameters,
    arch: model.arch,
    weightQuant,
    kvQuant,
    contextLength,
    attentionMethod,
    numGPUs,
    concurrentRequests: 1,
  };

  // Single-request baseline so we can show the breakdown for one user, then
  // figure out how many fit.
  const single = calculateVRAM(baseConfig);
  const budgetPerGPU = vram * util;
  const maxConc = maxConcurrentRequests(baseConfig, budgetPerGPU);

  // Recompute with the maximum batch to show full bar.
  const conc = Math.max(1, maxConc);
  const result = calculateVRAM({ ...baseConfig, concurrentRequests: conc });

  // Status pill: feasible? does any room remain?
  const fitsSingle = single.perGPU.total <= budgetPerGPU;
  if (!fitsSingle) {
    setStatusPill($("status-pill"), "bad", "Won't fit");
  } else if (maxConc >= 16) {
    setStatusPill($("status-pill"), "good", "Comfortable");
  } else if (maxConc >= 1) {
    setStatusPill($("status-pill"), "warn", "Tight");
  } else {
    setStatusPill($("status-pill"), "bad", "Won't fit");
  }

  // Top metric — single-request perGPU is the floor users should compare to.
  const totalRequired = single.perGPU.total;
  $("total-required").textContent = formatGB(totalRequired);
  $("total-available").textContent = `${formatGB(vram)} (vLLM uses ≤ ${formatGB(budgetPerGPU)})`;

  // Breakdown — show single-request numbers (per-GPU) so the bar matches the
  // floor case. KV cache for single request:
  $("b-weights").textContent = formatGB(single.perGPU.weights);
  $("b-kv").textContent = `${formatGB(single.perGPU.kv)}  · per request`;
  $("b-act").textContent = formatGB(single.perGPU.activations);
  $("b-overhead").textContent = formatGB(single.perGPU.overhead);

  // Bar segments scaled against the available VRAM (not the required) so users
  // can see how full the GPU gets at full capacity.
  drawBar({
    weights: single.perGPU.weights,
    kv: maxConc >= 1 ? (single.perGPU.kv * maxConc) : single.perGPU.kv,
    activations: single.perGPU.activations,
    overhead: single.perGPU.overhead,
    capacity: vram,
  });

  // Concurrent requests
  if (maxConc <= 0) {
    $("max-concurrent").textContent = "0";
    const need = single.perGPU.total - budgetPerGPU;
    $("max-concurrent-detail").textContent =
      need > 0
        ? `Single request alone exceeds the budget by ${formatGB(need)}. Try a smaller quant or shorter context.`
        : `KV cache for one request doesn't fit.`;
  } else {
    $("max-concurrent").textContent = maxConc.toLocaleString();
    const totalKvAtMax = single.perGPU.kv * maxConc;
    $("max-concurrent-detail").textContent = `≈ ${formatGB(
      totalKvAtMax,
    )} of KV cache total · ${(maxConc * contextLength).toLocaleString()} tokens in flight.`;
  }

  // KV / token + arch summary panel.
  $("kv-per-token").textContent = formatBytes(single.kvPerTokenBytes);
  $("kv-per-token-help").textContent = kvHelpText(model.arch, kvQuant, contextLength);
  $("arch-summary").innerHTML = archSummaryHTML(model);
  $("notes").innerHTML = notesHTML(model, weightQuant, attentionMethod, numGPUs, contextLength);
}

function kvHelpText(arch, kvQuant, contextLength) {
  if (!arch.cache) {
    return `2 · L (${arch.num_layers}) · n_kv (${arch.num_kv_heads}) · d_h (${arch.head_dim}) · ${KV_BYTES[kvQuant]} B`;
  }
  const growth = contextLength * kvCachePerTokenBytes(arch, kvQuant);
  const extra = kvPerRequestBytes(arch, kvQuant, contextLength) - growth;
  return extra > 0
    ? `Growth per token at long context, plus ${formatBytes(extra)} per request for layers with a bounded cache.`
    : `Sum over this model's ${arch.num_layers} layers; see the notes for what each layer caches.`;
}

function drawBar({ weights, kv, activations, overhead, capacity }) {
  const fill = $("bar-fill");
  fill.innerHTML = "";
  const segs = [
    { cls: "seg-weights", val: weights },
    { cls: "seg-kv", val: kv },
    { cls: "seg-act", val: activations },
    { cls: "seg-overhead", val: overhead },
  ];
  // Track width represents capacity. Render up to 100%; when total > capacity
  // overflow segments are clipped (red status pill already signals problem).
  const total = capacity;
  let used = 0;
  for (const s of segs) {
    used += s.val;
    const widthPct = Math.min(100, Math.max(0, (s.val / total) * 100));
    const div = document.createElement("div");
    div.className = `seg ${s.cls}`;
    div.style.width = widthPct + "%";
    fill.appendChild(div);
  }
  // Overall fill width
  fill.style.width = Math.min(100, (used / total) * 100) + "%";
}

function archSummaryHTML(model) {
  const a = model.arch;
  const rows = [
    ["params", formatParams(model.parameters)],
    ["layers", a.num_layers],
    ["hidden", a.hidden_size],
    ["heads (Q / KV)", `${a.num_heads} / ${a.num_kv_heads}`],
    ["head dim", a.head_dim],
    ["FFN intermediate", a.intermediate_size],
    ["attention", a.attention_type.toUpperCase()],
  ];
  if (a.type === "moe") rows.push(["experts (top-k)", `${a.num_experts} (${a.num_experts_per_token})`]);
  return rows
    .map(
      ([k, v]) =>
        `<div class="flex justify-between"><span class="text-[color:var(--muted)]">${k}</span><span class="mono">${v}</span></div>`,
    )
    .join("");
}

// Explain where the cache differs from "K and V for every layer and token".
function cacheNotes(arch) {
  const notes = [];
  const layout = arch.cache || [];
  if (arch.attention_type === "mla") {
    notes.push(
      `Uses <b>MLA</b> (Multi-head Latent Attention): each layer caches one compressed latent vector per token instead of separate keys and values for every head.`,
    );
  }
  const windows = [...new Set(layout.filter((g) => g.window).map((g) => g.window))];
  if (windows.length > 0) {
    notes.push(
      `Uses <b>sliding-window attention</b>: some layers keep only the last <b>${windows.map((w) => w.toLocaleString()).join(" / ")}</b> tokens, so their cache stops growing there.`,
    );
  }
  const stateBytes = layout.reduce((sum, g) => sum + g.layers * (g.state_bytes || 0), 0);
  if (stateBytes > 0) {
    notes.push(
      `Some layers keep a <b>fixed-size state</b> instead of a growing cache: ${formatBytes(stateBytes)} per request, whatever the context length.`,
    );
  }
  if (layout.some((g) => g.bytes)) {
    const all = layout.every((g) => !g.dim);
    notes.push(
      `vLLM stores ${all ? "this model's cache" : "the sparse-attention index keys"} in a fixed format, so the KV precision setting ${all ? "has no effect here" : "doesn't change that part"}.`,
    );
  }
  return notes;
}

// Models that ship pre-quantized: show the real size and the closest setting.
function nativeCheckpointNote(model) {
  const nativeGB = model.native.bytes / BYTES_PER_GB;
  const [label] = [["FP8", "fp8"], ["INT4", "int4"]]
    .map(([name, quant]) => [name, Math.abs(weightMemoryGB(model.parameters, quant) - nativeGB)])
    .sort((a, b) => a[1] - b[1])[0];
  return `The published checkpoint is <b>${model.native.format}</b> with <b>${formatGB(nativeGB)}</b> of weights on the GPU. <b>${label}</b> is the closest weight setting.`;
}

function notesHTML(model, quant, attention, numGPUs, ctx) {
  const notes = [];
  if (model.arch.type === "moe") {
    notes.push(
      `MoE: weights are sized for the full <b>${formatParams(model.parameters)}</b> parameter set (all experts must live in VRAM). Compute uses ~${formatParams(model.active_parameters || model.parameters)} active.`,
    );
  }
  notes.push(...cacheNotes(model.arch));
  if (model.note) notes.push(model.note);
  if (model.host_ram) {
    notes.push(
      `vLLM keeps this model's n-gram embedding tables in <b>CPU RAM</b>: plan for another <b>${formatGB(model.host_ram / BYTES_PER_GB)}</b> of host memory. They are not part of the VRAM estimate.`,
    );
  }
  if (model.native) notes.push(nativeCheckpointNote(model));
  if (attention === "standard" && ctx >= 4096) {
    notes.push(
      `<b>Standard attention</b> grows quadratically with context length. At ${ctx.toLocaleString()} tokens the activation column dominates — switch to FlashAttention or PagedAttention.`,
    );
  }
  if (numGPUs > 1) {
    notes.push(`Tensor parallel split across <b>${numGPUs} GPUs</b>: weights & KV are divided, plus a ~0.3 GB NCCL workspace per GPU.`);
  }
  if (quant === "fp32") notes.push(`FP32 weights double the memory of FP16/BF16. vLLM almost always runs in FP16/BF16 by default.`);
  if (quant === "awq" || quant === "gptq" || quant === "int4") {
    notes.push(`4-bit quantization shrinks weights ~4× but adds a small dequant-time activation buffer.`);
  }
  if (notes.length === 0) {
    notes.push(`Estimate is for a single forward pass; chunked prefill and CUDA graphs add small fixed overhead.`);
  }
  return notes.map((n) => `<p class="mb-2 last:mb-0">${n}</p>`).join("");
}

function bindEvents() {
  const ids = [
    "model-select",
    "weight-quant",
    "kv-quant",
    "context-length",
    "attention",
    "num-gpus",
    "vram",
    "util",
    "custom-params",
    "custom-layers",
    "custom-hidden",
    "custom-heads",
    "custom-kv-heads",
    "custom-head-dim",
    "custom-intermediate",
    "custom-vocab",
  ];
  for (const id of ids) {
    const el = $(id);
    el.addEventListener("input", update);
    el.addEventListener("change", update);
  }

  // Toggle custom architecture
  $("custom-model").addEventListener("change", (e) => {
    const on = e.target.checked;
    $("preset-fields").classList.toggle("hidden", on);
    $("custom-fields").classList.toggle("hidden", !on);
    update();
  });

  // GPU preset → fill VRAM
  $("gpu-select").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    if (opt && opt.dataset.vram) {
      $("vram").value = opt.dataset.vram;
      update();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  populateSelects();
  bindEvents();
  update();
});
