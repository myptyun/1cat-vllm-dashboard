"use strict";

const byId = (id) => document.getElementById(id);
let dashboardState = null;
let autoLogs = true;
let sparkHistory = [];
let sparkMinDecode = Infinity, sparkMaxDecode = 0;
let sparkMinPrefill = Infinity, sparkMaxPrefill = 0;
let vramHistory = [];
let tempHistory = [];
let powerHistory = [];

function number(value, digits = 1) {
  return Number(value || 0).toLocaleString("zh-CN", {
    maximumFractionDigits: digits,
  });
}

function duration(seconds) {
  let value = Math.max(Number(seconds || 0), 0);
  const days = Math.floor(value / 86400);
  value %= 86400;
  const hours = Math.floor(value / 3600);
  value %= 3600;
  const minutes = Math.floor(value / 60);
  if (days) return `${days}天 ${hours}小时`;
  if (hours) return `${hours}小时 ${minutes}分`;
  return `${minutes}分钟`;
}

function safeText(id, value) {
  const node = byId(id);
  if (node) node.textContent = value;
}

function latency(value) {
  return value == null ? "-" : `${number(value, value >= 100 ? 0 : 2)} ms`;
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function escapeHtml(value) {
  const node = document.createElement("span");
  node.textContent = String(value);
  return node.innerHTML;
}

function formatTokens(value) {
  const n = Number(value || 0);
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return n.toString();
}

function throughputText(metrics) {
  if (metrics.throughput_note === "kv_cache_growing_without_token_counters") {
    return `请求运行中，KV +${number(metrics.kv_cache_growth_per_min, 2)}%/min；vLLM 暂未上报新增 token`;
  }
  if (metrics.throughput_note === "running_without_new_token_counters") {
    return "请求运行中，但 vLLM token 计数暂未增长";
  }
  if (metrics.throughput_note === "engine_steps_without_prompt_generation_breakdown") {
    return `Engine step ${number(metrics.engine_step_tps, 1)} tok/s；vLLM 未拆分 prompt/generation`;
  }
  return metrics.throughput_source === "vllm_engine_log"
    ? "vLLM 引擎最近 45 秒平均"
    : "Prometheus 累计计数差值";
}

// === Row 1: Model Status Bar ===
function renderStatusBar(data) {
  const metrics = data.metrics;
  const running = metrics.running_requests || 0;
  const genTps = metrics.generation_tps || 0;
  const promptTps = metrics.prompt_tps || 0;

  let phase = "idle";
  let phaseLabel = "空闲";
  let phaseDesc = "无活跃请求";
  let progressWidth = 0;

  if (!data.service.healthy) {
    phase = "error";
    phaseLabel = "服务异常";
    phaseDesc = "推理服务未响应";
  } else if (running > 0 && genTps > 0) {
    phase = "generating";
    phaseLabel = `生成中 ${number(genTps)} tok/s`;
    phaseDesc = throughputText(metrics);
    progressWidth = Math.min(metrics.kv_cache_usage || 0, 100);
  } else if (running > 0 && promptTps > 0) {
    phase = "reading";
    phaseLabel = `Prefill ${number(promptTps)} tok/s`;
    phaseDesc = "正在预填充提示词";
    progressWidth = 50;
  } else if (running > 0) {
    phase = "generating";
    phaseLabel = "处理中";
    phaseDesc = throughputText(metrics);
    progressWidth = Math.min(metrics.kv_cache_usage || 0, 100);
  } else if (metrics.waiting_requests > 0) {
    phase = "loading";
    phaseLabel = "等待中";
    phaseDesc = `${metrics.waiting_requests} 个请求排队`;
    progressWidth = 20;
  }

  const dot = byId("phaseDot");
  dot.className = `phase-dot ${phase}`;
  safeText("phaseLabel", phaseLabel);
  safeText("phaseDesc", phaseDesc);
  byId("phaseProgressBar").style.width = `${progressWidth}%`;

  const totalTokens = (metrics.prompt_tokens_total || 0) + (metrics.generation_tokens_total || 0);
  safeText("msbTokens", `${number(totalTokens, 0)} tokens`);
  safeText("msbTps", `${number(genTps)} tok/s`);
}

// === Row 2: Core Metrics Cards ===
function renderCoreMetrics(data) {
  const model = data.model;
  const metrics = data.metrics;
  const gpus = data.gpus || [];
  const gpusExtended = (data.strata && data.strata.gpus_extended) || gpus;
  const system = (data.strata && data.strata.system) || {};

  // Card 1: Model
  safeText("ccModelName", model.id || "未加载");
  const modelParts = [];
  if (model.quantization) modelParts.push(model.quantization);
  if (model.dtype) modelParts.push(model.dtype);
  if (model.max_model_len) modelParts.push(`ctx ${formatTokens(model.max_model_len)}`);
  if (model.tensor_parallel_size) modelParts.push(`TP${model.tensor_parallel_size}`);
  safeText("ccModelSub", modelParts.join(" · ") || "--");

  const tagsHtml = [];
  if (model.gpu_memory_utilization) tagsHtml.push(`<span class="tag">显存${Number(model.gpu_memory_utilization) * 100}%</span>`);
  if (model.max_num_seqs) tagsHtml.push(`<span class="tag">并发${model.max_num_seqs}</span>`);
  if (model.attention_backend) tagsHtml.push(`<span class="tag">${escapeHtml(model.attention_backend)}</span>`);
  byId("ccModelTags").innerHTML = tagsHtml.join("");

  // Card 2: Speed (Strata style)
  const genTps = metrics.generation_tps || 0;
  const promptTps = metrics.prompt_tps || 0;
  safeText("ccDecodeTps", number(genTps));
  safeText("ccPromptTps", number(promptTps));

  // Card 3: GPU Load
  const avgUtil = gpus.length ? gpus.reduce((s, g) => s + (g.utilization || 0), 0) / gpus.length : 0;
  safeText("ccGpuLoad", `${Math.round(avgUtil)}%`);
  safeText("ccGpuLoadSub", `${gpus.length} 张 GPU`);
  byId("ccGpuLoadTags").innerHTML = gpus.map((g) =>
    `<span class="gpu-tag">GPU${g.index} ${Math.round(g.utilization)}%</span>`
  ).join("");
  drawSparkline("sparkGpuLoad", sparkHistory.map((h) => h.gen), "#31d69b");

  // Card 4: VRAM
  const usedMiB = gpus.reduce((s, g) => s + (g.memory_used || 0), 0);
  const totalMiB = gpus.reduce((s, g) => s + (g.memory_total || 0), 0);
  const usedGB = usedMiB / 1024;
  const totalGB = totalMiB / 1024;
  safeText("ccVramMain", `${number(usedGB)} / ${number(totalGB)} GB`);
  const vramPct = totalMiB ? Math.round(usedMiB / totalMiB * 100) : 0;
  safeText("ccVramSub", `${vramPct}% 使用`);
  byId("ccVramTags").innerHTML = gpus.map((g) =>
    `<span class="gpu-tag">GPU${g.index} ${number((g.memory_used || 0) / 1024)}G</span>`
  ).join("");
  vramHistory.push(vramPct);
  if (vramHistory.length > 60) vramHistory.shift();
  drawSparkline("sparkVram", vramHistory, "#24d5e8");

  // Card 5: GPU Temp
  const maxTemp = gpus.length ? Math.max(...gpus.map((g) => g.temperature || 0)) : 0;
  safeText("ccGpuTempMax", `${Math.round(maxTemp)}°C`);
  safeText("ccGpuTempSub", gpus.length ? `最高 ${Math.round(maxTemp)}°C` : "--");
  byId("ccGpuTempTags").innerHTML = gpus.map((g) =>
    `<span class="gpu-tag">GPU${g.index} ${Math.round(g.temperature)}°</span>`
  ).join("");
  tempHistory.push(maxTemp);
  if (tempHistory.length > 60) tempHistory.shift();
  drawSparkline("sparkGpuTemp", tempHistory, "#ff6577");

  // Card 6: Power
  const totalPower = gpus.length ? gpus.reduce((s, g) => s + (g.power || 0), 0) : 0;
  safeText("ccPowerTotal", `${Math.round(totalPower)}`);
  byId("ccPowerTags").innerHTML = gpus.map((g) =>
    `<span class="gpu-tag">GPU${g.index} ${Math.round(g.power)}W</span>`
  ).join("");
  powerHistory.push(totalPower);
  if (powerHistory.length > 60) powerHistory.shift();
  drawSparkline("sparkPowerGpu", powerHistory, "#f5b942");

  // Sparkline for speed (Strata: dual sparklines at bottom)
  sparkHistory.push({ gen: genTps, prompt: promptTps });
  if (sparkHistory.length > 60) sparkHistory.shift();

  // Track min/max (display like Strata: "min X · max Y")
  if (genTps > 0) { if (genTps < sparkMinDecode) sparkMinDecode = genTps; if (genTps > sparkMaxDecode) sparkMaxDecode = genTps; }
  if (promptTps > 0) { if (promptTps < sparkMinPrefill) sparkMinPrefill = promptTps; if (promptTps > sparkMaxPrefill) sparkMaxPrefill = promptTps; }

  // Update min/max text (static position, won't change card size)
  const dMin = sparkMinDecode === Infinity ? "--" : number(sparkMinDecode);
  const dMax = sparkMaxDecode > 0 ? number(sparkMaxDecode) : "--";
  const pMin = sparkMinPrefill === Infinity ? "--" : number(sparkMinPrefill);
  const pMax = sparkMaxPrefill > 0 ? number(sparkMaxPrefill) : "--";
  safeText("speedDecodeRange", `min ${dMin} · max ${dMax}`);
  safeText("speedPrefillRange", `min ${pMin} · max ${pMax}`);

  drawSparkline("sparkSpeedDecode", sparkHistory.map((h) => h.gen), "#24d5e8");
  drawSparkline("sparkSpeedPrefill", sparkHistory.map((h) => h.prompt), "#a78bfa");
}

// === Row 3: Hardware Info ===
function renderHardwareInfo(data) {
  const gpusExtended = (data.strata && data.strata.gpus_extended) || [];
  const system = (data.strata && data.strata.system) || {};
  const diskRates = (data.strata && data.strata.disk_rates) || {};

  // PCIe
  const firstGpu = gpusExtended[0] || {};
  if (firstGpu.pcie_gen != null) {
    safeText("hwPcie", `Gen${firstGpu.pcie_gen} x${firstGpu.pcie_width || "?"}`);
  } else {
    safeText("hwPcie", "--");
  }

  // CPU
  const container = data.container || {};
  if (system.cpu_load != null) {
    safeText("hwCpu", `${number(system.cpu_load)}%`);
    const cpus = container.host_logical_cpus || 0;
    const threads = cpus; // approximate
    safeText("hwCpuSub", `${cpus} cores · ${threads} threads`);
  } else {
    safeText("hwCpu", container.cpu_percent ? `${number(container.cpu_percent)}%` : "--");
    safeText("hwCpuSub", "");
  }

  // Disk
  if (diskRates.read_mbs != null || diskRates.write_mbs != null) {
    const r = diskRates.read_mbs != null ? `${number(diskRates.read_mbs)} MB/s` : "0";
    const w = diskRates.write_mbs != null ? `${number(diskRates.write_mbs)} MB/s` : "0";
    safeText("hwDisk", `${r} read, ${w} write`);
  } else {
    safeText("hwDisk", "--");
  }
}

// === Row 4: Context Ring + Recent Requests ===
function renderContextPanel(data) {
  const metrics = data.metrics;
  const model = data.model;
  const gpus = data.gpus || [];

  const kvUsage = metrics.kv_cache_usage || 0;
  const maxModelLen = metrics.max_model_len || model.max_model_len || 0;
  const kvTokens = maxModelLen ? Math.round(maxModelLen * kvUsage / 100) : 0;
  const cached = metrics.prompt_tokens_cached_total || 0;
  const running = metrics.running_requests || 0;
  const freeTokens = maxModelLen ? Math.max(maxModelLen - kvTokens, 0) : 0;

  safeText("kvRingPercent", `${Math.round(kvUsage)}%`);
  safeText("kvRingDetail", maxModelLen ? `${formatTokens(kvTokens)}/${formatTokens(maxModelLen)}` : `${Math.round(kvUsage)}%`);

  safeText("ctxCached", `${formatTokens(cached)}`);
  safeText("ctxRead", `${formatTokens(metrics.prompt_tokens_total || 0)}`);
  safeText("ctxActive", `${formatTokens(kvTokens)}`);
  safeText("ctxFree", maxModelLen ? `${formatTokens(freeTokens)}` : "--");

  // Draw ring
  drawKvRing("kvRingCanvas", kvUsage);

  // Info bars with progress bars (reference style)
  const system = (data.strata && data.strata.system) || {};
  const maxTemp = gpus.length ? Math.max(...gpus.map((g) => g.temperature || 0)) : 0;
  const totalVramGB = gpus.reduce((s, g) => s + (g.memory_total || 0), 0) / 1024;
  const usedVramGB = gpus.reduce((s, g) => s + (g.memory_used || 0), 0) / 1024;
  const infoBars = byId("contextInfoBars");
  const items = [];

  if (totalVramGB > 0) {
    const pct = Math.round(usedVramGB / totalVramGB * 100);
    items.push({ label: "显存内专家", value: `${number(usedVramGB)} / ${number(totalVramGB)} GB`, pct, color: "var(--green)" });
  }
  if (system.ram_total_gb) {
    const pct = Math.round((system.ram_used_gb || 0) / system.ram_total_gb * 100);
    items.push({ label: "系统内存", value: `${number(system.ram_used_gb || 0)} / ${number(system.ram_total_gb)} GB`, pct, color: "var(--cyan)" });
  }
  items.push({ label: "GPU 温度", value: `${Math.round(maxTemp)} °C`, pct: Math.min(maxTemp / 90 * 100, 100), color: "var(--amber)" });

  infoBars.innerHTML = items.map((item) =>
    `<div class="info-bar">
      <div class="info-header"><span>${escapeHtml(item.label)}</span><strong>${escapeHtml(item.value)}</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${item.pct}%;background:${item.color}"></div></div>
    </div>`
  ).join("");
}

function renderRecentRequests(data) {
  const stats = (data.metrics && data.metrics.recent_engine_stats) || [];
  const body = byId("requestsBody");

  if (!stats.length) {
    body.innerHTML = '<tr><td colspan="7" class="empty-row">暂无请求数据</td></tr>';
    safeText("requestsCount", "0 条");
    return;
  }

  safeText("requestsCount", `${stats.length} 条`);
  body.innerHTML = stats.slice(-100).reverse().map((item) => {
    const active = item.running > 0 || item.generation_tps > 0;
    const statusClass = active ? "req-status-ok" : "";
    const statusText = active ? "运行中" : "空闲";
    return `<tr>
      <td>${escapeHtml(item.time || "--")}</td>
      <td class="${statusClass}">${statusText}</td>
      <td>${number(item.prompt_tps)}</td>
      <td>${number(item.generation_tps)}</td>
      <td>${item.running || 0} / ${item.waiting || 0}</td>
      <td>${number(item.kv_cache_pct)}%</td>
      <td>${item.request_count != null ? item.request_count : "-"}</td>
    </tr>`;
  }).join("");
}

// === Row 5: Session Cache ===
function renderSessionCache(data) {
  const metrics = data.metrics;
  const system = (data.strata && data.strata.system) || {};
  const model = data.model;

  const maxNumSeqs = model.max_num_seqs || 0;
  const running = metrics.running_requests || 0;
  safeText("scSessions", `${running}/${maxNumSeqs || "?"}`);

  if (system.ram_used_gb != null) {
    safeText("scRam", `${number(system.ram_used_gb)} / ${number(system.ram_total_gb)} GB`);
  } else {
    safeText("scRam", "--");
  }

  const promptTotal = metrics.prompt_tokens_total || 0;
  const cachedTotal = metrics.prompt_tokens_cached_total || 0;
  const reuseRate = promptTotal > 0 ? Math.round(cachedTotal / promptTotal * 100) : 0;
  safeText("scLastReq", `${formatTokens(cachedTotal)} of ${formatTokens(promptTotal)} prompt tokens reused`);

  safeText("scReused", `${number(cachedTotal, 0)} tokens (${reuseRate}% of all prompt tokens)`);

  // Estimate parked/restored from preemptions
  const preemptions = metrics.preemptions_total || 0;
  safeText("scParked", `${number(preemptions, 0)} evictions`);
  safeText("scLastSwitch", "--");
}

// === Ring Chart (KV Cache) ===
function drawKvRing(canvasId, percent) {
  const canvas = byId(canvasId);
  if (!canvas) return;
  const ratio = window.devicePixelRatio || 1;
  const size = 160;
  canvas.width = size * ratio;
  canvas.height = size * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;
  const radius = 65;
  const lineWidth = 12;
  const startAngle = -Math.PI / 2;
  const endAngle = startAngle + (Math.PI * 2 * Math.min(percent, 100) / 100);

  // Background ring
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(130,175,202,.12)";
  ctx.lineWidth = lineWidth;
  ctx.stroke();

  // Foreground ring
  if (percent > 0) {
    ctx.beginPath();
    ctx.arc(cx, cy, radius, startAngle, endAngle);
    ctx.strokeStyle = percent > 80 ? "#ff6577" : percent > 60 ? "#f5b942" : "#24d5e8";
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";
    ctx.stroke();
  }
}

// === Sparkline (smooth Bezier) ===
function drawSparkline(canvasId, values, color) {
  const canvas = byId(canvasId);
  if (!canvas || !values.length) return;
  const ratio = window.devicePixelRatio || 1;
  const parent = canvas.parentElement;
  // Use offsetWidth/offsetHeight for reliably sized elements
  const width = canvas.offsetWidth || (parent ? parent.clientWidth : 200);
  const height = canvas.offsetHeight || 32;
  if (width <= 0 || height <= 0) return;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const max = Math.max(...values, 1);
  const topPad = 3;
  const step = values.length > 1 ? width / (values.length - 1) : width;

  // Compute points
  const points = values.map((v, i) => ({
    x: i * step,
    y: height - (Number(v || 0) / max) * (height - topPad)
  }));

  // Smooth Bezier curve helper
  function drawSmoothLine(pts) {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(i - 1, 0)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(i + 2, pts.length - 1)];
      const cp1x = p1.x + (p2.x - p0.x) / 6;
      const cp1y = p1.y + (p2.y - p0.y) / 6;
      const cp2x = p2.x - (p3.x - p1.x) / 6;
      const cp2y = p2.y - (p3.y - p1.y) / 6;
      ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
    }
  }

  // Fill gradient
  drawSmoothLine(points);
  ctx.lineTo((values.length - 1) * step, height);
  ctx.lineTo(0, height);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, hexToRgba(color, 0.25));
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  drawSmoothLine(points);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

// === Line Charts (existing, preserved) ===
function setupCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = Number(canvas.getAttribute("height")) || 190;
  if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
    canvas.width = width * ratio;
    canvas.height = height * ratio;
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height };
}

function drawSmoothLine(ctx, pts) {
  if (pts.length < 2) return;
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(i - 1, 0)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(i + 2, pts.length - 1)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
  }
}

function drawLineChart(canvasId, series, maxOverride = null) {
  const canvas = byId(canvasId);
  const { context, width, height } = setupCanvas(canvas);
  const padding = { top: 12, right: 12, bottom: 24, left: 42 };
  const plotWidth = Math.max(width - padding.left - padding.right, 1);
  const plotHeight = height - padding.top - padding.bottom;
  const values = series.flatMap((item) => item.values);
  let max = maxOverride || Math.max(...values, 1);
  max = max <= 10 ? Math.ceil(max) : Math.ceil(max / 10) * 10;

  context.strokeStyle = "rgba(130,175,202,.14)";
  context.fillStyle = "#6f8b9c";
  context.font = "10px Segoe UI";
  context.lineWidth = 1;
  for (let index = 0; index <= 4; index += 1) {
    const y = padding.top + plotHeight * index / 4;
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
    context.fillText(number(max * (4 - index) / 4, 0), 4, y + 3);
  }
  const count = Math.max(...series.map((item) => item.values.length), 1);
  series.forEach((item) => {
    const pts = item.values.map((value, index) => ({
      x: padding.left + (count <= 1 ? 0 : index / (count - 1) * plotWidth),
      y: padding.top + plotHeight - Math.min(Number(value || 0) / max, 1) * plotHeight
    }));

    // Smooth line
    context.beginPath();
    context.strokeStyle = item.color;
    context.lineWidth = 2;
    drawSmoothLine(context, pts);
    context.stroke();

    // Dots
    pts.forEach((p, index) => {
      if (Number(item.values[index] || 0) <= 0) return;
      context.beginPath();
      context.fillStyle = item.color;
      context.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
      context.fill();
    });
  });
  context.fillStyle = "#6f8b9c";
  context.fillText("较早", padding.left, height - 4);
  context.fillText("现在", width - padding.right - 22, height - 4);
}

function drawCharts(history) {
  const samples = history.slice(-80);
  const generationValues = samples.map((item) => item.generation_tps);
  const promptValues = samples.map((item) => item.prompt_tps);
  const maxTps = Math.max(...generationValues, ...promptValues, 0);
  safeText("throughputChartMax", `窗口峰值 ${number(maxTps)} tok/s`);

  // Combined throughput chart (Prefill + Decode)
  drawLineChart("generationChart", [
    { color: "#24d5e8", values: promptValues },
    { color: "#a78bfa", values: generationValues },
  ]);

  drawLineChart("loadChart", [
    { color: "#f5b942", values: samples.map((item) => item.kv_cache_usage) },
    { color: "#31d69b", values: samples.map((item) => item.running_requests) },
  ], 100);
}

// === Engine History Chart (from container logs, 10s intervals) ===
function drawEngineHistoryChart(engineHistory) {
  if (!engineHistory || !engineHistory.length) {
    safeText("engineHistoryInfo", "0 条记录");
    return;
  }

  const samples = engineHistory.slice(-120); // last 120 entries = ~20 minutes
  const promptValues = samples.map((item) => item.prompt_tps || 0);
  const genValues = samples.map((item) => item.generation_tps || 0);
  const kvValues = samples.map((item) => item.kv_cache_pct || 0);
  const runningValues = samples.map((item) => item.running || 0);

  const promptMax = Math.max(...promptValues, 1);
  const genMax = Math.max(...genValues, 1);
  const info = `${samples.length} 条 · Prefill 峰值 ${number(promptMax)} · Decode 峰值 ${number(genMax)} tok/s`;
  safeText("engineHistoryInfo", info);

  // Draw multi-series chart with dual Y axes
  const canvas = byId("engineHistoryChart");
  if (!canvas) return;
  const { context, width, height } = setupCanvas(canvas);
  const padding = { top: 12, right: 50, bottom: 24, left: 50 };
  const plotWidth = Math.max(width - padding.left - padding.right, 1);
  const plotHeight = height - padding.top - padding.bottom;

  // Token Y axis (left) - for prompt/gen tps
  const tokenMax = Math.max(promptMax, genMax, 1);
  const tokenAxisMax = tokenMax <= 10 ? Math.ceil(tokenMax) : Math.ceil(tokenMax / 10) * 10;

  // Percentage Y axis (right) - for KV cache %
  const pctMax = 100;

  // Grid lines
  context.strokeStyle = "rgba(130,175,202,.14)";
  context.fillStyle = "#6f8b9c";
  context.font = "10px Segoe UI";
  context.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padding.top + plotHeight * i / 4;
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
    // Left axis labels (tokens)
    context.fillText(number(tokenAxisMax * (4 - i) / 4, 0), 4, y + 3);
    // Right axis labels (percentage)
    context.fillText(`${Math.round(pctMax * (4 - i) / 4)}%`, width - padding.right + 4, y + 3);
  }

  const count = samples.length;
  const step = count > 1 ? plotWidth / (count - 1) : plotWidth;

  // Draw KV cache % (amber, right axis)
  context.beginPath();
  context.strokeStyle = "#f5b942";
  context.lineWidth = 1.5;
  kvValues.forEach((v, i) => {
    const x = padding.left + i * step;
    const y = padding.top + plotHeight - Math.min(v / pctMax, 1) * plotHeight;
    if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();

  // Draw running requests (green, scaled to token axis)
  const runMax = Math.max(...runningValues, 1);
  context.beginPath();
  context.strokeStyle = "#31d69b";
  context.lineWidth = 1.5;
  runningValues.forEach((v, i) => {
    const x = padding.left + i * step;
    const y = padding.top + plotHeight - Math.min(v / Math.max(runMax, tokenAxisMax / 10), 1) * plotHeight;
    if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();

  // Draw prompt tps (cyan, left axis) with fill
  context.beginPath();
  context.moveTo(padding.left, padding.top + plotHeight);
  promptValues.forEach((v, i) => {
    const x = padding.left + i * step;
    const y = padding.top + plotHeight - Math.min(v / tokenAxisMax, 1) * plotHeight;
    context.lineTo(x, y);
  });
  context.lineTo(padding.left + (count - 1) * step, padding.top + plotHeight);
  context.closePath();
  const grad = context.createLinearGradient(0, padding.top, 0, padding.top + plotHeight);
  grad.addColorStop(0, "rgba(36,213,232,.2)");
  grad.addColorStop(1, "rgba(36,213,232,0)");
  context.fillStyle = grad;
  context.fill();

  context.beginPath();
  context.strokeStyle = "#24d5e8";
  context.lineWidth = 2;
  promptValues.forEach((v, i) => {
    const x = padding.left + i * step;
    const y = padding.top + plotHeight - Math.min(v / tokenAxisMax, 1) * plotHeight;
    if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();

  // Draw generation tps (violet, left axis)
  context.beginPath();
  context.strokeStyle = "#a78bfa";
  context.lineWidth = 2;
  genValues.forEach((v, i) => {
    const x = padding.left + i * step;
    const y = padding.top + plotHeight - Math.min(v / tokenAxisMax, 1) * plotHeight;
    if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();

  // X axis labels
  context.fillStyle = "#6f8b9c";
  if (count > 0) {
    context.fillText(samples[0].time || "较早", padding.left, height - 4);
    context.fillText(samples[count - 1].time || "现在", width - padding.right - 30, height - 4);
  }
}

// === Power ===
let powerStats = null;
let powerChartRange = "week";
let powerWHist = [];
let powerTotalHist = [];
let powerIntervals = null;

function renderPower(power) {
  const section = byId("powerSection");
  if (!power || !power.available) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");

  const status = byId("powerStatus");
  if (power.online) {
    status.textContent = "通信正常";
    status.className = "badge ok";
  } else {
    status.textContent = "离线";
    status.className = "badge bad";
  }

  // Main cards
  safeText("powerCurrentW", power.active_power_w != null ? number(power.active_power_w, 1) : "--");
  safeText("ccPowerTotalW", power.active_power_w != null ? `${Math.round(power.active_power_w)}` : "--");

  // Track total power for dual sparkline
  const totalW = power.active_power_w || 0;
  powerTotalHist.push(totalW);
  if (powerTotalHist.length > 60) powerTotalHist.shift();
  drawSparkline("sparkPowerTotal", powerTotalHist, "#24d5e8");

  // Track power W for sparkline
  const currentW = power.active_power_w || 0;
  powerWHist.push(currentW);
  if (powerWHist.length > 60) powerWHist.shift();
  drawSparkline("sparkPowerW", powerWHist, "#24d5e8");

  // Draw mini bar charts from intervals data
  if (powerIntervals) {
    drawMiniBarChart("miniBarToday", powerIntervals.today || [], "#31d69b");
    drawMiniBarChart("miniBarMonth", powerIntervals.monthly || [], "#a78bfa");
    drawMiniBarChart("miniBarYesterday", powerIntervals.yesterday || [], "#f5b942");
  }

  // Detail grid
  safeText("powerVoltage", power.voltage_v != null ? `${number(power.voltage_v, 2)} V` : "-- V");
  safeText("powerCurrent", power.current_a != null ? `${number(power.current_a, 3)} A` : "-- A");
  safeText("powerTotalKwh", power.total_energy_kwh != null ? `${number(power.total_energy_kwh, 3)} kWh` : "-- kWh");
  safeText("powerFactor", power.power_factor != null ? number(power.power_factor, 3) : "--");
  safeText("powerFreq", power.frequency_hz != null ? `${number(power.frequency_hz, 2)} Hz` : "-- Hz");
  safeText("powerTemp", power.temperature_c != null ? `${number(power.temperature_c, 1)} °C` : "-- °C");
}

async function fetchPowerStats() {
  try {
    const res = await fetch("/api/power-stats", { cache: "no-store" });
    if (res.ok) {
      powerStats = await res.json();
      updatePowerStatsDisplay();
    }
  } catch (e) {
    // silently fail
  }
}

function updatePowerStatsDisplay() {
  if (!powerStats) return;
  safeText("powerTodayKwh", powerStats.today_kwh != null ? number(powerStats.today_kwh, 2) : "--");
  safeText("powerYesterdayKwh", powerStats.yesterday_kwh != null ? number(powerStats.yesterday_kwh, 2) : "--");
  safeText("powerMonthKwh", powerStats.month_kwh != null ? number(powerStats.month_kwh, 1) : "--");
  drawPowerChart();
}

async function fetchPowerIntervals() {
  try {
    const res = await fetch("/api/power-intervals", { cache: "no-store" });
    if (res.ok) {
      powerIntervals = await res.json();
      drawMiniBarChart("miniBarToday", powerIntervals.today || [], "#31d69b");
      drawMiniBarChart("miniBarMonth", powerIntervals.monthly || [], "#a78bfa");
      drawMiniBarChart("miniBarYesterday", powerIntervals.yesterday || [], "#f5b942");
    }
  } catch (e) {
    // silently fail
  }
}

function drawMiniBarChart(canvasId, values, color) {
  const canvas = byId(canvasId);
  if (!canvas || !values.length) return;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.offsetWidth || 200;
  const height = canvas.offsetHeight || 30;
  if (width <= 0 || height <= 0) return;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // Only show last N bars to keep them visible
  const maxBars = Math.min(values.length, Math.floor(width / 3));
  const slice = values.slice(-maxBars);
  if (!slice.length) return;

  const max = Math.max(...slice, 0.01);
  const barW = Math.max(width / slice.length - 1, 1);

  slice.forEach((v, i) => {
    const x = i * (barW + 1);
    const barH = (Number(v || 0) / max) * (height - 2);
    const y = height - barH;
    ctx.fillStyle = hexToRgba(color, 0.6 + (i / slice.length) * 0.4);
    ctx.fillRect(x, y, barW, barH);
  });
}

function drawPowerChart() {
  if (!powerStats) return;
  const canvas = byId("powerChartCanvas");
  if (!canvas) return;

  let data = [];
  let totalLabel = "";
  let dateLabel = "";

  if (powerChartRange === "week" && powerStats.weekly) {
    data = powerStats.weekly.map(d => ({ label: d.date.slice(5), value: d.kwh }));
    totalLabel = data.reduce((s, d) => s + d.value, 0).toFixed(1);
    dateLabel = data.length ? `${data[0].label} - ${data[data.length-1].label}` : "--";
  } else if (powerChartRange === "month" && powerStats.monthly) {
    data = powerStats.monthly.map(d => ({ label: d.date.slice(5), value: d.kwh }));
    totalLabel = data.reduce((s, d) => s + d.value, 0).toFixed(1);
    dateLabel = data.length ? `${data[0].label} - ${data[data.length-1].label}` : "--";
  } else if (powerChartRange === "year" && powerStats.yearly) {
    data = powerStats.yearly.map(d => ({ label: d.month, value: d.kwh }));
    totalLabel = data.reduce((s, d) => s + d.value, 0).toFixed(1);
    dateLabel = "近12个月";
  }

  safeText("powerChartTotal", totalLabel || "0");
  safeText("powerChartDate", dateLabel);

  if (!data.length) {
    const ctx = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 300;
    const h = 160;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#6f8b9c";
    ctx.font = "13px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("暂无数据", w / 2, h / 2);
    return;
  }

  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  const h = 160;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padding = { top: 10, right: 10, bottom: 30, left: 40 };
  const plotW = w - padding.left - padding.right;
  const plotH = h - padding.top - padding.bottom;
  const maxVal = Math.max(...data.map(d => d.value), 0.1);
  const barW = Math.min(plotW / data.length - 4, 40);
  const gap = (plotW - barW * data.length) / (data.length + 1);

  // Grid lines
  ctx.strokeStyle = "rgba(130,175,202,.1)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padding.top + plotH * i / 4;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();
    ctx.fillStyle = "#6f8b9c";
    ctx.font = "10px Segoe UI";
    ctx.textAlign = "right";
    ctx.fillText((maxVal * (4 - i) / 4).toFixed(1), padding.left - 4, y + 3);
  }

  // Bars - dark blue style like reference
  data.forEach((d, i) => {
    const x = padding.left + gap + i * (barW + gap);
    const barH = (d.value / maxVal) * plotH;
    const y = padding.top + plotH - barH;

    // Dark blue bar with gradient
    const grad = ctx.createLinearGradient(x, y, x, padding.top + plotH);
    grad.addColorStop(0, "rgba(59, 130, 246, 0.9)");
    grad.addColorStop(1, "rgba(37, 99, 235, 0.6)");
    ctx.fillStyle = grad;

    // Rounded top
    const r = Math.min(2, barW / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + barW - r, y);
    ctx.quadraticCurveTo(x + barW, y, x + barW, y + r);
    ctx.lineTo(x + barW, padding.top + plotH);
    ctx.lineTo(x, padding.top + plotH);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.fill();

    // Label
    ctx.fillStyle = "#6f8b9c";
    ctx.font = "9px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(d.label, x + barW / 2, h - 8);

    // Value on top
    if (d.value > 0) {
      ctx.fillStyle = "#e7f3f9";
      ctx.font = "10px Segoe UI";
      ctx.fillText(d.value.toFixed(2), x + barW / 2, y - 4);
    }
  });
}

// Power chart toggle and tabs
function initPowerChart() {
  const toggle = byId("powerChartToggle");
  const panel = byId("powerChartPanel");
  if (toggle && panel) {
    toggle.addEventListener("click", () => {
      panel.classList.toggle("hidden");
      toggle.textContent = panel.classList.contains("hidden") ? "▸ 统计" : "▾ 收起";
      if (!panel.classList.contains("hidden")) drawPowerChart();
    });
  }

  document.querySelectorAll(".power-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".power-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      powerChartRange = btn.dataset.range;
      drawPowerChart();
    });
  });
}

// === Main render ===
function renderState(data) {
  dashboardState = data;
  const container = data.container;
  const service = data.service;
  const model = data.model;
  const metrics = data.metrics;
  const healthy = service.healthy;

  // Top status
  byId("liveDot").className = `status-dot ${healthy ? "ok" : "bad"}`;
  safeText("serviceStatus", healthy ? "推理服务正常" : container.running ? "推理 API 异常" : "目标容器未运行");
  safeText("updatedAt", data.updated_at ? `更新 ${new Date(data.updated_at).toLocaleString("zh-CN")}` : "等待首次采集");

  // Row 1: Status bar
  renderStatusBar(data);

  // Row 2: Core metrics
  renderCoreMetrics(data);

  // Row 3: Hardware info
  renderHardwareInfo(data);

  // Row 4: Context + Requests
  renderContextPanel(data);
  renderRecentRequests(data);

  // Row 5: Session cache
  renderSessionCache(data);

  // Preserve existing sections
  safeText("promptTotal", number(metrics.prompt_tokens_total, 0));
  safeText("generationTotal", number(metrics.generation_tokens_total, 0));
  safeText("successTotal", number(metrics.requests_stop_total, 0));
  safeText("lengthTotal", number(metrics.requests_length_total, 0));
  safeText("abortTotal", number(metrics.requests_abort_total, 0));
  safeText("errorTotal", number(metrics.request_errors_total, 0));
  safeText("preemptionsTotal", number(metrics.preemptions_total, 0));
  safeText("prefixHitRate", `${number(metrics.prefix_cache_hit_rate)}%`);

  safeText("cpuCores", `${number(container.cpu_cores, 2)} 核`);
  safeText("cpuHostPercent", `${number(container.cpu_host_percent, 2)}%`);
  safeText("cpuCapacityPercent", `${number(container.cpu_capacity_percent, 2)}%`);
  safeText("cpuPercent", `${number(container.cpu_percent)}%`);
  safeText("cpuCapacity", `${number(container.cpu_capacity_cores, 2)} / ${number(container.host_logical_cpus, 0)} 核`);
  safeText("memoryUsage", container.memory_usage);
  safeText("memoryPercent", `${number(container.memory_percent)}%`);
  safeText("netIo", container.net_io);
  safeText("blockIo", container.block_io);
  safeText("pids", number(container.pids, 0));
  safeText("containerId", container.id);

  safeText("recentTtft", latency(metrics.recent_ttft_ms));
  safeText("recentTpot", latency(metrics.recent_tpot_ms));
  safeText("recentE2e", latency(metrics.recent_e2e_ms));
  safeText("recentQueue", latency(metrics.recent_queue_ms));
  safeText("recentLatencyAt", metrics.recent_latency_at
    ? `样本时间 ${new Date(metrics.recent_latency_at).toLocaleTimeString("zh-CN")}`
    : "等待新样本");

  // Charts
  drawCharts(data.history || []);
  drawEngineHistoryChart(data.engine_history || []);

  // Power
  renderPower(data.power);

  // Errors
  const errorPanel = byId("errorPanel");
  const errors = data.collector_errors || [];
  errorPanel.classList.toggle("hidden", errors.length === 0);
  errorPanel.textContent = errors.join(" · ");
}

// === Fetch ===
async function fetchState() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderState(await response.json());
  } catch (error) {
    byId("liveDot").className = "status-dot bad";
    safeText("serviceStatus", "面板连接失败");
    safeText("updatedAt", error.message);
  }
}

async function fetchLogs() {
  try {
    const response = await fetch("/api/logs", { cache: "no-store" });
    const data = await response.json();
    safeText("logBox", data.log || "暂无日志");
    safeText("logBadge", `${data.line_count || 0} 行 · 隐藏 ${data.filtered_count || 0} 条采集探测 · ${data.error_count || 0} 错误 · ${data.warning_count || 0} 警告`);
    const box = byId("logBox");
    box.scrollTop = box.scrollHeight;
  } catch (error) {
    safeText("logBox", `日志读取失败: ${error.message}`);
  }
}

byId("refreshLogButton").addEventListener("click", fetchLogs);
byId("autoLogButton").addEventListener("click", () => {
  autoLogs = !autoLogs;
  safeText("autoLogButton", `自动刷新：${autoLogs ? "开" : "关"}`);
});
window.addEventListener("resize", () => {
  if (dashboardState) {
    drawCharts(dashboardState.history || []);
    drawEngineHistoryChart(dashboardState.engine_history || []);
    renderCoreMetrics(dashboardState);
    renderContextPanel(dashboardState);
    drawPowerChart();
  }
});

// Initialize power chart
initPowerChart();

fetchState();
fetchLogs();
fetchPowerStats();
fetchPowerIntervals();
setInterval(fetchState, 3000);
setInterval(() => { if (autoLogs) fetchLogs(); }, 10000);
setInterval(fetchPowerStats, 30000);
setInterval(fetchPowerIntervals, 60000); // Refresh interval data every 60s