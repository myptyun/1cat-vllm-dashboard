"use strict";

const byId = (id) => document.getElementById(id);
let dashboardState = null;
let autoLogs = true;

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

function renderTags(model) {
  const values = [
    model.quantization && `量化 ${model.quantization}`,
    model.dtype && `精度 ${model.dtype}`,
    model.max_model_len && `上下文 ${number(model.max_model_len, 0)}`,
    model.tensor_parallel_size && `TP ${model.tensor_parallel_size}`,
    model.gpu_memory_utilization && `显存目标 ${Number(model.gpu_memory_utilization) * 100}%`,
    model.max_num_seqs && `并发 ${model.max_num_seqs}`,
    model.max_num_batched_tokens && `Batch ${model.max_num_batched_tokens}`,
    model.attention_backend && `Attention ${model.attention_backend}`,
  ].filter(Boolean);
  byId("modelTags").innerHTML = values.map((value) => `<span class="tag">${escapeHtml(value)}</span>`).join("");
}

function escapeHtml(value) {
  const node = document.createElement("span");
  node.textContent = String(value);
  return node.innerHTML;
}

function renderGpus(gpus) {
  const grid = byId("gpuGrid");
  if (!gpus.length) {
    grid.innerHTML = '<article class="gpu-card"><span class="subtle">暂无 GPU 数据，请检查目标容器中的 nvidia-smi。</span></article>';
    safeText("gpuSummary", "未检测到 GPU");
    return;
  }
  const used = gpus.reduce((sum, gpu) => sum + Number(gpu.memory_used || 0), 0);
  const total = gpus.reduce((sum, gpu) => sum + Number(gpu.memory_total || 0), 0);
  safeText("gpuSummary", `${gpus.length} 张 GPU · 显存 ${number(used / 1024)} / ${number(total / 1024)} GiB`);
  grid.innerHTML = gpus.map((gpu) => {
    const memoryPercent = gpu.memory_total ? gpu.memory_used / gpu.memory_total * 100 : 0;
    return `
      <article class="gpu-card">
        <div class="gpu-head">
          <strong>${escapeHtml(gpu.name)}</strong>
          <span class="gpu-index">GPU ${gpu.index}</span>
        </div>
        <div class="gpu-top">
          <div class="gpu-value">${number(gpu.utilization, 0)}<small>% UTIL</small></div>
          <div class="progress"><i style="width:${Math.min(memoryPercent, 100)}%"></i></div>
        </div>
        <div class="gpu-stats">
          <div><span>显存</span><strong>${number(gpu.memory_used / 1024)} / ${number(gpu.memory_total / 1024)} GiB</strong></div>
          <div><span>温度</span><strong>${number(gpu.temperature, 0)} °C</strong></div>
          <div><span>功耗 / 上限</span><strong>${number(gpu.power)} / ${number(gpu.power_limit, 0)} W</strong></div>
          <div><span>显存占比</span><strong>${number(memoryPercent)}%</strong></div>
        </div>
      </article>`;
  }).join("");
}

function renderState(data) {
  dashboardState = data;
  const container = data.container;
  const service = data.service;
  const model = data.model;
  const metrics = data.metrics;
  const healthy = service.healthy;

  byId("liveDot").className = `status-dot ${healthy ? "ok" : "bad"}`;
  safeText("serviceStatus", healthy ? "推理服务正常" : container.running ? "推理 API 异常" : "目标容器未运行");
  safeText("updatedAt", data.updated_at ? `更新 ${new Date(data.updated_at).toLocaleString("zh-CN")}` : "等待首次采集");
  safeText("modelName", model.id || "未加载");
  safeText("containerName", data.target.container);
  safeText("uptime", container.running ? duration(container.uptime_seconds) : "-");
  safeText("latency", service.latency_ms == null ? "-" : `${number(service.latency_ms)} ms`);
  safeText("restartCount", number(container.restart_count, 0));
  safeText("imageName", container.image);
  safeText("controlState", container.status.toUpperCase());
  safeText("resourceSummary", `CPU ${number(container.cpu_cores, 2)} 核 / 整机 ${number(container.cpu_host_percent)}% · RAM ${number(container.memory_percent)}%`);
  safeText("containerId", container.id);

  const badge = byId("containerBadge");
  badge.textContent = container.status.toUpperCase();
  badge.className = `badge ${container.running ? "ok" : container.exists ? "bad" : "muted"}`;
  renderTags(model);

  safeText("generationTps", number(metrics.generation_tps));
  safeText("promptTps", number(metrics.prompt_tps));
  safeText("throughputSource", metrics.throughput_source === "vllm_engine_log"
    ? "vLLM 引擎最近 10 秒平均"
    : "Prometheus 累计计数差值");
  safeText("throughputSource", throughputText(metrics));
  safeText("requestQueue", `${metrics.running_requests} / ${metrics.waiting_requests}`);
  safeText("requestsTotal", `累计 ${number(metrics.requests_total, 0)}`);
  safeText("kvUsage", number(metrics.kv_cache_usage));
  byId("kvBar").style.width = `${Math.min(Number(metrics.kv_cache_usage || 0), 100)}%`;
  safeText("lastActivity", data.last_activity_at ? `最近活动 ${new Date(data.last_activity_at).toLocaleTimeString("zh-CN")}` : "暂无活动");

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
  safeText("recentTtft", latency(metrics.recent_ttft_ms));
  safeText("recentTpot", latency(metrics.recent_tpot_ms));
  safeText("recentE2e", latency(metrics.recent_e2e_ms));
  safeText("recentQueue", latency(metrics.recent_queue_ms));
  safeText("recentLatencyAt", metrics.recent_latency_at
    ? `样本时间 ${new Date(metrics.recent_latency_at).toLocaleTimeString("zh-CN")}`
    : "等待新样本");

  renderGpus(data.gpus || []);
  drawCharts(data.history || []);
  renderStrata(data.strata);

  const errorPanel = byId("errorPanel");
  const errors = data.collector_errors || [];
  errorPanel.classList.toggle("hidden", errors.length === 0);
  errorPanel.textContent = errors.join(" · ");
}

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
    context.beginPath();
    context.strokeStyle = item.color;
    context.lineWidth = 2;
    item.values.forEach((value, index) => {
      const x = padding.left + (count <= 1 ? 0 : index / (count - 1) * plotWidth);
      const y = padding.top + plotHeight - Math.min(Number(value || 0) / max, 1) * plotHeight;
      if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
    item.values.forEach((value, index) => {
      if (Number(value || 0) <= 0) return;
      const x = padding.left + (count <= 1 ? 0 : index / (count - 1) * plotWidth);
      const y = padding.top + plotHeight - Math.min(Number(value) / max, 1) * plotHeight;
      context.beginPath();
      context.fillStyle = item.color;
      context.arc(x, y, 2.2, 0, Math.PI * 2);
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
  const generationMax = Math.max(...generationValues, 0);
  const promptMax = Math.max(...promptValues, 0);
  safeText("generationChartMax", `窗口峰值 ${number(generationMax)} tok/s`);
  safeText("promptChartMax", `窗口峰值 ${number(promptMax)} tok/s`);
  drawLineChart("generationChart", [
    { color: "#24d5e8", values: generationValues },
  ]);
  drawLineChart("promptChart", [
    { color: "#a78bfa", values: promptValues },
  ]);
  drawLineChart("loadChart", [
    { color: "#f5b942", values: samples.map((item) => item.kv_cache_usage) },
    { color: "#31d69b", values: samples.map((item) => item.running_requests) },
  ], 100);
}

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

async function performAction(action) {
  const labels = { start: "启动", stop: "停止", restart: "重启" };
  if (!window.confirm(`确认${labels[action]}容器 ${dashboardState?.target?.container || ""}？`)) return;
  document.querySelectorAll(".button").forEach((button) => { button.disabled = true; });
  safeText("actionMessage", `正在${labels[action]}...`);
  try {
    const response = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
    const data = await response.json();
    safeText("actionMessage", data.message);
    await fetchState();
  } catch (error) {
    safeText("actionMessage", `操作失败: ${error.message}`);
  } finally {
    document.querySelectorAll(".button").forEach((button) => { button.disabled = false; });
  }
}

document.querySelectorAll(".button").forEach((button) => {
  button.addEventListener("click", () => performAction(button.dataset.action));
});
byId("refreshLogButton").addEventListener("click", fetchLogs);
byId("autoLogButton").addEventListener("click", () => {
  autoLogs = !autoLogs;
  safeText("autoLogButton", `自动刷新：${autoLogs ? "开" : "关"}`);
});
window.addEventListener("resize", () => dashboardState && drawCharts(dashboardState.history || []));

// --- Strata-style enhanced monitoring (direct collection) ---

function renderStrata(strata) {
  const section = byId("strataSection");
  if (!strata || !strata.available) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");

  // Summary line
  const gpus = strata.gpus_extended || [];
  const system = strata.system || {};
  const temps = strata.temperatures || {};
  
  let summary = `GPU ${gpus.length} 张`;
  if (system.ram_used_gb) {
    summary += ` · RAM ${number(system.ram_used_gb)}/${number(system.ram_total_gb)} GB`;
  }
  if (strata.energy_wh) {
    summary += ` · 能耗 ${number(strata.energy_wh)} Wh`;
  }
  safeText("strataSummary", summary);

  // Render GPU cards with extended metrics
  renderStrataGpus(gpus);
  
  // Render system stats
  renderStrataSystem(system, temps, strata);
  
  // Hide phase indicator and context panels (not applicable for direct collection)
  byId("strataPhase").parentElement.style.display = "none";
  document.querySelector("#strataSection .detail-grid").style.display = "none";
  document.querySelector("#strataSection .chart-grid").style.display = "none";
}

function renderStrataGpus(gpus) {
  const grid = byId("strataGpuGrid");
  if (!gpus.length) {
    grid.innerHTML = '<article class="gpu-card"><span class="subtle">暂无 GPU 扩展数据</span></article>';
    return;
  }
  grid.innerHTML = gpus.map((gpu) => {
    const extras = [
      gpu.pcie_gen != null && `<div><span>PCIe</span><strong>Gen${gpu.pcie_gen} x${gpu.pcie_width || "?"}</strong></div>`,
      gpu.fan_pct != null && `<div><span>风扇</span><strong>${number(gpu.fan_pct)}%</strong></div>`,
      gpu.clock_mhz != null && `<div><span>时钟</span><strong>${number(gpu.clock_mhz)} MHz</strong></div>`,
      gpu.temperature != null && `<div><span>温度</span><strong>${number(gpu.temperature)} °C</strong></div>`,
      gpu.power != null && `<div><span>功耗</span><strong>${number(gpu.power)} W</strong></div>`,
    ].filter(Boolean).join("");

    return `<article class="gpu-card">
      <div class="gpu-head">
        <strong>GPU ${escapeHtml(String(gpu.index ?? "?"))}</strong>
        <span class="gpu-index">${escapeHtml(gpu.name || "")}</span>
      </div>
      <div class="gpu-stats">${extras}</div>
    </article>`;
  }).join("");
}

function renderStrataSystem(system, temps, strata) {
  const container = byId("strataSystemStats");
  const items = [
    ["CPU 负载", system.cpu_load != null ? `${number(system.cpu_load)}%` : "-"],
    ["RAM", system.ram_used_gb != null ? `${number(system.ram_used_gb)} / ${number(system.ram_total_gb)} GB` : "-"],
    ["CPU 温度", temps.cpu_temp_c != null ? `${number(temps.cpu_temp_c)} °C` : "-"],
    ["SSD 温度", temps.ssd_temp_c != null ? `${number(temps.ssd_temp_c)} °C` : "-"],
  ];
  
  // Add disk rates if available
  if (strata.disk_rates) {
    if (strata.disk_rates.read_mbs != null) {
      items.push(["磁盘读取", `${number(strata.disk_rates.read_mbs)} MB/s`]);
    }
    if (strata.disk_rates.write_mbs != null) {
      items.push(["磁盘写入", `${number(strata.disk_rates.write_mbs)} MB/s`]);
    }
  }
  
  container.innerHTML = items.map(([label, value]) =>
    `<div><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`
  ).join("");

  // Update energy display
  safeText("strataEnergy", strata.energy_wh ? `能耗 ${number(strata.energy_wh)} Wh` : "能耗 --");
}

fetchState();
fetchLogs();
setInterval(fetchState, 3000);
setInterval(() => { if (autoLogs) fetchLogs(); }, 10000);
