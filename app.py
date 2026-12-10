#!/usr/bin/env python3
"""1CAT vLLM monitoring dashboard."""

from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse, urlunparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
HOST = os.getenv("DASHBOARD_HOST", "0.0.0.0")
PORT = int(os.getenv("DASHBOARD_PORT", "9090"))
POLL_INTERVAL = max(float(os.getenv("POLL_INTERVAL", "3")), 1.0)
TARGET_CONTAINER_CONFIG = os.getenv("TARGET_CONTAINER", "auto").strip() or "auto"
AUTO_DISCOVER_CONTAINER = os.getenv("AUTO_DISCOVER_CONTAINER", "1").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
CONTAINER = TARGET_CONTAINER_CONFIG if TARGET_CONTAINER_CONFIG.lower() != "auto" else ""
VLLM_URL = ""
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "").strip()
LOG_LINES = min(max(int(os.getenv("LOG_LINES", "200")), 20), 2000)
HISTORY_LIMIT = min(max(int(os.getenv("HISTORY_LIMIT", "240")), 20), 2000)
HEALTH_INTERVAL = max(float(os.getenv("HEALTH_INTERVAL", "15")), POLL_INTERVAL)
MODEL_INTERVAL = max(float(os.getenv("MODEL_INTERVAL", "60")), HEALTH_INTERVAL)
STRATA_URL = os.getenv("STRATA_URL", "").strip().rstrip("/")
STRATA_INTERVAL = max(float(os.getenv("STRATA_INTERVAL", "5")), POLL_INTERVAL)
POWER_URL = os.getenv("POWER_URL", "http://10.0.0.110/").strip().rstrip("/")
POWER_INTERVAL = max(float(os.getenv("POWER_INTERVAL", "10")), POLL_INTERVAL)
ENGINE_HISTORY_LIMIT = min(max(int(os.getenv("ENGINE_HISTORY_LIMIT", "600")), 60), 5000)

DB_PATH = Path(__file__).resolve().parent / "data" / "power_history.db"

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
METRIC_RE = re.compile(
    r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?:\{(?P<labels>.*)\})?\s+'
    r'(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|Inf|-Inf)$'
)


def normalize_vllm_url(value: str) -> str:
    """Accept either an API root or a full /v1/models URL."""
    raw = (value or "http://127.0.0.1:8000").strip().rstrip("/")
    if not raw:
        raw = "http://127.0.0.1:8000"
    parsed = urlparse(raw)
    if not parsed.scheme:
        parsed = urlparse(f"http://{raw}")
    path = parsed.path.rstrip("/")
    for suffix in ("/v1/models", "/health", "/metrics"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urlunparse(
        (
            parsed.scheme or "http",
            parsed.netloc,
            path.rstrip("/"),
            "",
            "",
            "",
        )
    ).rstrip("/")


VLLM_URL = normalize_vllm_url(os.getenv("VLLM_URL", "http://127.0.0.1:8000"))


def initial_state() -> dict[str, Any]:
    return {
        "updated_at": None,
        "dashboard": {"version": "1.0.0", "poll_interval": POLL_INTERVAL},
        "target": {"container": CONTAINER, "vllm_url": VLLM_URL},
        "container": {
            "exists": False,
            "status": "unknown",
            "running": False,
            "health": "unknown",
            "image": "-",
            "id": "-",
            "started_at": None,
            "uptime_seconds": 0,
            "restart_count": 0,
            "cpu_percent": 0,
            "cpu_cores": 0,
            "cpu_host_percent": 0,
            "cpu_capacity_percent": 0,
            "cpu_capacity_cores": 0,
            "host_logical_cpus": 0,
            "memory_percent": 0,
            "memory_usage": "-",
            "net_io": "-",
            "block_io": "-",
            "pids": 0,
        },
        "service": {"healthy": False, "latency_ms": None, "error": "等待首次采集"},
        "model": {
            "id": "未加载",
            "max_model_len": 0,
            "root": None,
            "quantization": None,
            "dtype": None,
            "tensor_parallel_size": None,
            "gpu_memory_utilization": None,
            "max_num_seqs": None,
            "max_num_batched_tokens": None,
            "attention_backend": None,
        },
        "gpus": [],
        "metrics": {
            "running_requests": 0,
            "waiting_requests": 0,
            "kv_cache_usage": 0,
            "prompt_tps": 0,
            "generation_tps": 0,
            "engine_step_tps": 0,
            "spec_decode_accepted_tps": 0,
            "spec_decode_draft_tps": 0,
            "throughput_source": "waiting",
            "throughput_note": "waiting",
            "kv_cache_growth_per_min": 0,
            "prompt_tokens_total": 0,
            "generation_tokens_total": 0,
            "requests_total": 0,
            "requests_stop_total": 0,
            "requests_length_total": 0,
            "requests_abort_total": 0,
            "request_errors_total": 0,
            "preemptions_total": 0,
            "prefix_cache_hit_rate": 0,
            "prompt_tokens_cached_total": 0,
            "prompt_tokens_local_compute": 0,
            "prompt_tokens_local_cache_hit": 0,
            "recent_ttft_ms": None,
            "recent_tpot_ms": None,
            "recent_e2e_ms": None,
            "recent_queue_ms": None,
            "recent_prefill_ms": None,
            "recent_decode_ms": None,
            "recent_inference_ms": None,
            "max_model_len": 0,
            "recent_latency_at": None,
            "recent_engine_stats": [],
        },
        "history": [],
        "engine_history": [],
        "last_activity_at": None,
        "collector_errors": [],
        "strata": {
            "available": True,  # Now always available since we collect directly
            "last_poll": None,
            "error": None,
            "gpus_extended": [],  # GPU with PCIe, fan, clock
            "system": {},  # CPU load, RAM, disk IO
            "temperatures": {},  # CPU/SSD temps
            "energy_wh": 0.0,  # Accumulated energy
            "disk_rates": {},  # Disk read/write rates
        },
        "power": {
            "available": False,
            "error": None,
            "online": False,
            "voltage_v": None,
            "current_a": None,
            "active_power_w": None,
            "total_energy_kwh": None,
            "power_factor": None,
            "frequency_hz": None,
            "temperature_c": None,
            "co2_kg": None,
        },
    }


state = initial_state()
state_lock = threading.Lock()
stop_event = threading.Event()
previous_counters: dict[str, float] = {}
previous_counter_time: float | None = None
host_logical_cpus_cache: int | None = None
service_cache = {"healthy": False, "latency_ms": None, "error": "等待健康检查"}
models_payload_cache: dict[str, Any] = {}
last_health_check = 0.0
last_model_check = 0.0
latency_sample_cache = {
    "recent_ttft_ms": None,
    "recent_tpot_ms": None,
    "recent_e2e_ms": None,
    "recent_queue_ms": None,
    "recent_latency_at": None,
}
last_strata_poll = 0.0
engine_history: list[dict[str, Any]] = []
_engine_history_times: set[str] = set()
_power_db_lock = threading.Lock()


def init_power_db() -> None:
    """Initialize SQLite database for power history."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))

    # Migrate: check if old schema exists and recreate
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='power_daily'")
    if cursor.fetchone():
        # Check if migration needed (old schema has total_kwh, new has consumption_kwh)
        cols = [row[1] for row in conn.execute("PRAGMA table_info(power_daily)").fetchall()]
        if "consumption_kwh" not in cols:
            conn.execute("DROP TABLE power_daily")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS power_daily (
            date TEXT PRIMARY KEY,
            max_power_w REAL DEFAULT 0,
            min_meter_kwh REAL DEFAULT 0,
            max_meter_kwh REAL DEFAULT 0,
            consumption_kwh REAL DEFAULT 0,
            samples INTEGER DEFAULT 0,
            updated_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS power_daily (
            date TEXT PRIMARY KEY,
            max_power_w REAL DEFAULT 0,
            min_meter_kwh REAL DEFAULT 0,
            max_meter_kwh REAL DEFAULT 0,
            consumption_kwh REAL DEFAULT 0,
            samples INTEGER DEFAULT 0,
            updated_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS power_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            active_power_w REAL,
            total_energy_kwh REAL,
            date TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_power_samples_date ON power_samples(date)")
    conn.commit()
    conn.close()


def save_power_sample(power_w: float, total_kwh: float) -> None:
    """Save a power sample and update daily consumption.

    Daily consumption is calculated as: max_meter - min_meter for that day.
    This gives the incremental usage from midnight onwards.
    """
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    timestamp = now.isoformat(timespec="seconds")

    with _power_db_lock:
        conn = sqlite3.connect(str(DB_PATH))
        try:
            # Insert sample
            conn.execute(
                "INSERT INTO power_samples (timestamp, active_power_w, total_energy_kwh, date) VALUES (?, ?, ?, ?)",
                (timestamp, power_w, total_kwh, date_str)
            )

            # Update daily summary: track min/max meter readings and max power
            conn.execute("""
                INSERT INTO power_daily (date, max_power_w, min_meter_kwh, max_meter_kwh, consumption_kwh, samples, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(date) DO UPDATE SET
                    max_power_w = MAX(max_power_w, excluded.max_power_w),
                    min_meter_kwh = MIN(min_meter_kwh, excluded.min_meter_kwh),
                    max_meter_kwh = MAX(max_meter_kwh, excluded.max_meter_kwh),
                    consumption_kwh = MAX(max_meter_kwh, excluded.max_meter_kwh) - MIN(min_meter_kwh, excluded.min_meter_kwh),
                    samples = samples + 1,
                    updated_at = excluded.updated_at
            """, (date_str, power_w, total_kwh, total_kwh, 0, timestamp))

            # Cleanup old samples (keep 365 days for yearly stats)
            cutoff = (now - timedelta(days=365)).strftime("%Y-%m-%d")
            conn.execute("DELETE FROM power_samples WHERE date < ?", (cutoff,))
            conn.execute("DELETE FROM power_daily WHERE date < ?", (cutoff,))

            conn.commit()
        finally:
            conn.close()


def get_power_stats() -> dict[str, Any]:
    """Get power consumption statistics for today, yesterday, and month."""
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    month_start = (now - timedelta(days=30)).strftime("%Y-%m-%d")
    week_start = (now - timedelta(days=7)).strftime("%Y-%m-%d")
    year_start = (now - timedelta(days=365)).strftime("%Y-%m-%d")

    with _power_db_lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        try:
            # Today's data
            today_row = conn.execute(
                "SELECT consumption_kwh FROM power_daily WHERE date = ?", (today,)
            ).fetchone()
            today_kwh = today_row["consumption_kwh"] if today_row else 0

            # Yesterday's data
            yesterday_row = conn.execute(
                "SELECT consumption_kwh FROM power_daily WHERE date = ?", (yesterday,)
            ).fetchone()
            yesterday_kwh = yesterday_row["consumption_kwh"] if yesterday_row else 0

            # Last 30 days total
            month_row = conn.execute(
                "SELECT SUM(consumption_kwh) as total FROM power_daily WHERE date >= ?", (month_start,)
            ).fetchone()
            month_kwh = month_row["total"] if month_row and month_row["total"] else 0

            # Weekly data (last 7 days)
            week_rows = conn.execute("""
                SELECT date, consumption_kwh FROM power_daily
                WHERE date >= ? ORDER BY date
            """, (week_start,)).fetchall()

            # Monthly data (last 30 days)
            month_rows = conn.execute("""
                SELECT date, consumption_kwh FROM power_daily
                WHERE date >= ? ORDER BY date
            """, (month_start,)).fetchall()

            # Yearly data (group by month for last 12 months)
            year_rows = conn.execute("""
                SELECT strftime('%Y-%m', date) as month, SUM(consumption_kwh) as kwh
                FROM power_daily WHERE date >= ?
                GROUP BY month ORDER BY month
            """, (year_start,)).fetchall()

            return {
                "today_kwh": round(today_kwh, 3),
                "yesterday_kwh": round(yesterday_kwh, 3),
                "month_kwh": round(month_kwh, 3),
                "weekly": [{"date": r["date"], "kwh": round(r["consumption_kwh"], 3)} for r in week_rows],
                "monthly": [{"date": r["date"], "kwh": round(r["consumption_kwh"], 3)} for r in month_rows],
                "yearly": [{"month": r["month"], "kwh": round(r["kwh"], 3)} for r in year_rows],
            }
        finally:
            conn.close()


def get_power_intervals() -> dict[str, Any]:
    """Get power consumption at ~10-minute intervals for today and yesterday (for mini bar charts)."""
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    # Last 30 days for monthly mini chart
    month_dates = [(now - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(30)]

    with _power_db_lock:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        try:
            def get_intervals(date_str: str) -> list[float]:
                """Get kWh consumption per ~10min interval for a given date."""
                rows = conn.execute(
                    "SELECT timestamp, total_energy_kwh FROM power_samples WHERE date = ? ORDER BY timestamp",
                    (date_str,)
                ).fetchall()
                if len(rows) < 2:
                    return [round(r["total_energy_kwh"], 3) for r in rows]
                # Sample every ~10 minutes (samples come every ~10s, so every 60th sample)
                interval_size = 60
                intervals = []
                for i in range(0, len(rows), interval_size):
                    intervals.append(round(rows[i]["total_energy_kwh"], 3))
                return intervals

            def get_intervals_as_kwh(date_str: str) -> list[float]:
                """Convert meter readings to consumption per interval."""
                readings = get_intervals(date_str)
                if not readings:
                    return []
                # Consumption per bar = difference between consecutive readings
                # Show cumulative from start of day
                base = readings[0]
                return [round(r - base, 4) for r in readings]

            today_intervals = get_intervals_as_kwh(today)
            yesterday_intervals = get_intervals_as_kwh(yesterday)

            # Monthly: daily totals for last 30 days
            monthly = []
            for d in month_dates:
                row = conn.execute("SELECT consumption_kwh FROM power_daily WHERE date = ?", (d,)).fetchone()
                monthly.append(round(row["consumption_kwh"], 3) if row else 0)

            return {
                "today": today_intervals,
                "yesterday": yesterday_intervals,
                "monthly": monthly,
            }
        finally:
            conn.close()


def run_command(args: list[str], timeout: int = 8) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def docker(*args: str, timeout: int = 8) -> subprocess.CompletedProcess[str]:
    return run_command(["docker", *args], timeout=timeout)


def vllm_port() -> int | None:
    parsed = urlparse(VLLM_URL)
    if parsed.port:
        return parsed.port
    if parsed.scheme == "https":
        return 443
    if parsed.scheme == "http":
        return 80
    return None


def parse_docker_ps_json(output: str) -> list[dict[str, Any]]:
    containers = []
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            containers.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return containers


def container_matches_port(container: dict[str, Any], port: int | None) -> bool:
    if port is None:
        return False
    ports = str(container.get("Ports") or "")
    return f":{port}->" in ports or f"->{port}/" in ports


def container_score(container: dict[str, Any], port: int | None) -> int:
    text = " ".join(
        str(container.get(key) or "").lower() for key in ("Names", "Image", "Command")
    )
    score = 0
    if container_matches_port(container, port):
        score += 100
    if "vllm" in text:
        score += 50
    if "qwen" in text:
        score += 10
    return score


HOST_NETWORK_RECHECK_SECONDS = 30.0
_network_mode_cache: dict[str, tuple[float, str]] = {}


def container_excluded(container: dict[str, Any]) -> bool:
    """面板自身容器永远不作为候选目标。"""
    text = " ".join(
        str(container.get(key) or "").lower() for key in ("Names", "Image")
    )
    return "dashboard" in text


def network_mode(name: str) -> str:
    """带 30 秒缓存地查看容器网络模式（host 网络容器 Ports 为空）。"""
    now = time.monotonic()
    cached = _network_mode_cache.get(name)
    if cached and now - cached[0] < HOST_NETWORK_RECHECK_SECONDS:
        return cached[1]
    result = docker(
        "inspect", "--format", "{{.HostConfig.NetworkMode}}", name, timeout=5
    )
    mode = result.stdout.strip().lower() if result.returncode == 0 else ""
    _network_mode_cache[name] = (now, mode)
    return mode


def discover_container() -> tuple[str, str | None]:
    result = docker("ps", "--format", "{{json .}}", timeout=8)
    if result.returncode != 0:
        return "", (result.stderr or result.stdout).strip() or "docker ps 失败"

    containers = parse_docker_ps_json(result.stdout)
    port = vllm_port()
    candidates = [
        container
        for container in containers
        if not container_excluded(container)
        and container_score(container, port) > 0
    ]
    if not candidates:
        return "", "未自动发现 vLLM 容器，请在 .env 设置 TARGET_CONTAINER"

    scores = {id(container): container_score(container, port) for container in candidates}
    if not any(container_matches_port(container, port) for container in candidates):
        # host 网络容器没有端口映射，通过 inspect NetworkMode 补上端口加分
        for container in candidates:
            name = str(container.get("Names") or container.get("ID") or "")
            if name and network_mode(name) == "host":
                scores[id(container)] += 100

    best_score = max(scores.values())
    best = [container for container in candidates if scores[id(container)] == best_score]
    if len(best) > 1:
        names = ", ".join(str(c.get("Names") or c.get("ID")) for c in best)
        return "", f"发现多个候选容器，请在 .env 指定 TARGET_CONTAINER: {names}"
    winner = best[0]
    return str(winner.get("Names") or winner.get("ID") or ""), None


def resolve_container() -> tuple[str, str | None]:
    if TARGET_CONTAINER_CONFIG.lower() != "auto":
        return TARGET_CONTAINER_CONFIG, None
    if not AUTO_DISCOVER_CONTAINER:
        return "", "TARGET_CONTAINER=auto 但 AUTO_DISCOVER_CONTAINER 已关闭"
    return discover_container()


def refresh_target() -> str | None:
    global CONTAINER
    container, error = resolve_container()
    if container:
        CONTAINER = container
    return error


def fetch(path: str, timeout: float = 4) -> tuple[int, bytes, float]:
    started = time.perf_counter()
    headers = {"User-Agent": "1cat-vllm-dashboard/1.0"}
    if VLLM_API_KEY:
        headers["Authorization"] = f"Bearer {VLLM_API_KEY}"
    request = urllib.request.Request(
        f"{VLLM_URL}{path}",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, body, (time.perf_counter() - started) * 1000
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), (time.perf_counter() - started) * 1000


def parse_labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    labels: dict[str, str] = {}
    for match in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"])*)"', raw):
        labels[match.group(1)] = bytes(match.group(2), "utf-8").decode("unicode_escape")
    return labels


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    samples = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        samples.append((match.group("name"), parse_labels(match.group("labels")), value))
    return samples


def metric_sum(
    samples: list[tuple[str, dict[str, str], float]],
    name: str,
    labels: dict[str, str] | None = None,
) -> float:
    labels = labels or {}
    return sum(
        value
        for metric_name, metric_labels, value in samples
        if metric_name == name
        and all(metric_labels.get(key) == expected for key, expected in labels.items())
    )


def metric_first(
    samples: list[tuple[str, dict[str, str], float]], name: str, default: float = 0
) -> float:
    for metric_name, _labels, value in samples:
        if metric_name == name:
            return value
    return default


def parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_percent(value: str | None) -> float:
    if not value:
        return 0
    try:
        return float(value.rstrip("%"))
    except ValueError:
        return 0


def parse_cpuset_count(value: str | None) -> int:
    if not value:
        return 0
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(part))
    return len(cpus)


def get_host_logical_cpus() -> int:
    global host_logical_cpus_cache
    if host_logical_cpus_cache:
        return host_logical_cpus_cache
    result = docker("info", "--format", "{{.NCPU}}")
    try:
        host_logical_cpus_cache = max(int(result.stdout.strip()), 1)
    except ValueError:
        host_logical_cpus_cache = max(os.cpu_count() or 1, 1)
    return host_logical_cpus_cache


def container_cpu_capacity(host_config: dict[str, Any], host_cpus: int) -> float:
    cpuset_count = parse_cpuset_count(host_config.get("CpusetCpus"))
    nano_cpus = int(host_config.get("NanoCpus") or 0)
    quota = int(host_config.get("CpuQuota") or 0)
    period = int(host_config.get("CpuPeriod") or 0)
    limits = [float(host_cpus)]
    if cpuset_count:
        limits.append(float(cpuset_count))
    if nano_cpus > 0:
        limits.append(nano_cpus / 1_000_000_000)
    if quota > 0 and period > 0:
        limits.append(quota / period)
    return max(min(limits), 0.01)


def inspect_container() -> tuple[dict[str, Any], dict[str, Any]]:
    if not CONTAINER:
        return initial_state()["container"], {
            "error": "目标容器未配置或未自动发现",
            "cmd": [],
        }
    result = docker("inspect", CONTAINER)
    if result.returncode != 0:
        error = (result.stderr or result.stdout).strip() or "容器不存在"
        return initial_state()["container"], {"error": error, "cmd": []}

    data = json.loads(result.stdout)[0]
    raw_state = data.get("State", {})
    config = data.get("Config", {})
    host_config = data.get("HostConfig", {})
    host_cpus = get_host_logical_cpus()
    cpu_capacity = container_cpu_capacity(host_config, host_cpus)
    started = parse_iso_datetime(raw_state.get("StartedAt"))
    uptime = 0
    if raw_state.get("Running") and started:
        uptime = max(int((datetime.now(timezone.utc) - started).total_seconds()), 0)
    health = (raw_state.get("Health") or {}).get("Status")
    if not health:
        health = "running" if raw_state.get("Running") else raw_state.get("Status", "unknown")

    container = {
        "exists": True,
        "status": raw_state.get("Status", "unknown"),
        "running": bool(raw_state.get("Running")),
        "health": health,
        "image": config.get("Image", "-"),
        "id": data.get("Id", "-")[:12],
        "started_at": raw_state.get("StartedAt"),
        "uptime_seconds": uptime,
        "restart_count": data.get("RestartCount", 0),
        "cpu_percent": 0,
        "cpu_cores": 0,
        "cpu_host_percent": 0,
        "cpu_capacity_percent": 0,
        "cpu_capacity_cores": round(cpu_capacity, 2),
        "host_logical_cpus": host_cpus,
        "memory_percent": 0,
        "memory_usage": "-",
        "net_io": "-",
        "block_io": "-",
        "pids": 0,
    }
    return container, {"cmd": config.get("Cmd") or [], "error": None}


def collect_container_stats(container: dict[str, Any]) -> None:
    if not container["running"]:
        return
    result = docker("stats", CONTAINER, "--no-stream", "--format", "{{json .}}", timeout=12)
    if result.returncode != 0 or not result.stdout.strip():
        return
    stats = json.loads(result.stdout.strip().splitlines()[-1])
    docker_cpu_percent = parse_percent(stats.get("CPUPerc"))
    cpu_cores = docker_cpu_percent / 100
    host_cpus = max(int(container.get("host_logical_cpus") or 1), 1)
    cpu_capacity = max(float(container.get("cpu_capacity_cores") or host_cpus), 0.01)
    container.update(
        {
            "cpu_percent": docker_cpu_percent,
            "cpu_cores": round(cpu_cores, 2),
            "cpu_host_percent": round(cpu_cores / host_cpus * 100, 2),
            "cpu_capacity_percent": round(cpu_cores / cpu_capacity * 100, 2),
            "memory_percent": parse_percent(stats.get("MemPerc")),
            "memory_usage": stats.get("MemUsage", "-"),
            "net_io": stats.get("NetIO", "-"),
            "block_io": stats.get("BlockIO", "-"),
            "pids": int(stats.get("PIDs") or 0),
        }
    )


NVIDIA_SMI_QUERY = (
    "--query-gpu=index,name,temperature.gpu,power.draw,power.limit,"
    "memory.used,memory.total,utilization.gpu,utilization.memory"
)
NVIDIA_SMI_FORMAT = "--format=csv,noheader,nounits"


def collect_gpus_with(command: list[str]) -> list[dict[str, Any]]:
    result = run_command(command, timeout=10)
    if result.returncode != 0:
        return []
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "temperature": float(parts[2]),
                    "power": float(parts[3]),
                    "power_limit": float(parts[4]),
                    "memory_used": float(parts[5]),
                    "memory_total": float(parts[6]),
                    "utilization": float(parts[7]),
                    "memory_utilization": float(parts[8]),
                }
            )
        except ValueError:
            continue
    return gpus


def collect_gpus(container_running: bool) -> list[dict[str, Any]]:
    if container_running and CONTAINER:
        gpus = collect_gpus_with(
            [
                "docker",
                "exec",
                CONTAINER,
                "nvidia-smi",
                NVIDIA_SMI_QUERY,
                NVIDIA_SMI_FORMAT,
            ]
        )
        if gpus:
            return gpus
    # 宿主机挂载了 nvidia-smi 及 libnvidia-ml 时直接在容器内执行
    return collect_gpus_with(["nvidia-smi", NVIDIA_SMI_QUERY, NVIDIA_SMI_FORMAT])


# --- Strata-style enhanced monitoring (ported from Strata source) ---

# GPU extended metrics query (PCIe, fan, clock)
NVIDIA_SMI_EXTENDED_QUERY = (
    "--query-gpu=index,name,temperature.gpu,power.draw,power.limit,"
    "memory.used,memory.total,utilization.gpu,utilization.memory,"
    "pcie.link.gen.current,pcie.link.width.current,fan.speed,clocks.current.graphics"
)


def collect_gpus_extended(container_running: bool) -> list[dict[str, Any]]:
    """Collect GPU metrics with Strata-style extended data (PCIe, fan, clock).

    Tries docker exec into the target container first (which has nvidia-smi),
    then falls back to basic GPU data from collect_gpus().
    """
    # Try docker exec into target container for extended metrics
    if container_running and CONTAINER:
        try:
            result = run_command(
                [
                    "docker", "exec", CONTAINER,
                    "nvidia-smi", NVIDIA_SMI_EXTENDED_QUERY, NVIDIA_SMI_FORMAT,
                ],
                timeout=10,
            )
            if result.returncode == 0:
                extended = _parse_extended_gpus(result.stdout)
                if extended:
                    return extended
        except Exception:
            pass

    # Fallback: return basic GPU data without extended fields
    return collect_gpus(container_running)


def _parse_extended_gpus(stdout: str) -> list[dict[str, Any]]:
    """Parse nvidia-smi extended output."""
    gpus = []
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 13:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "temperature": float(parts[2]),
                "power": float(parts[3]),
                "power_limit": float(parts[4]),
                "memory_used": float(parts[5]),
                "memory_total": float(parts[6]),
                "utilization": float(parts[7]),
                "memory_utilization": float(parts[8]),
                "pcie_gen": int(parts[9]) if parts[9].isdigit() else None,
                "pcie_width": int(parts[10]) if parts[10].isdigit() else None,
                "fan_pct": float(parts[11]) if parts[11] not in ["[N/A]", "N/A"] else None,
                "clock_mhz": float(parts[12]) if parts[12] not in ["[N/A]", "N/A"] else None,
            })
        except (ValueError, IndexError):
            continue
    return gpus


def collect_system_telemetry() -> dict[str, Any]:
    """Collect system metrics (CPU load, RAM, disk IO) - ported from Strata's system-telemetry.mjs."""
    result = {}
    
    # CPU load from /proc/stat
    try:
        with open("/proc/stat", "r") as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith("cpu "):
                    parts = line.split()
                    if len(parts) >= 8:
                        user, nice, system, idle, iowait = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                        total = user + nice + system + idle + iowait
                        if total > 0:
                            result["cpu_load"] = round(100 * (1 - idle / total), 1)
                    break
    except Exception:
        pass
    
    # Memory from /proc/meminfo
    try:
        with open("/proc/meminfo", "r") as f:
            meminfo = {}
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1])
            
            total_gb = meminfo.get("MemTotal", 0) / 1024 / 1024
            available_gb = meminfo.get("MemAvailable", 0) / 1024 / 1024
            used_gb = total_gb - available_gb
            
            result["ram_used_gb"] = round(used_gb, 2)
            result["ram_total_gb"] = round(total_gb, 2)
    except Exception:
        pass
    
    # Disk IO from /proc/diskstats
    try:
        read_bytes = 0
        write_bytes = 0
        with open("/proc/diskstats", "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 10:
                    device = parts[2]
                    # Skip loop, ram, dm, md, zram devices
                    if any(device.startswith(prefix) for prefix in ["loop", "ram", "dm-", "md", "zram"]):
                        continue
                    reads = int(parts[5]) * 512  # sectors to bytes
                    writes = int(parts[9]) * 512
                    read_bytes += reads
                    write_bytes += writes
        
        # Store for rate calculation (need previous values)
        result["_disk_read_bytes"] = read_bytes
        result["_disk_write_bytes"] = write_bytes
    except Exception:
        pass
    
    return result


def collect_temperatures() -> dict[str, Any]:
    """Collect CPU and SSD temperatures - ported from Strata's temperature-telemetry.mjs."""
    result = {"cpu_temp_c": None, "ssd_temp_c": None}
    
    cpu_sensors = {"coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal"}
    disk_sensors = {"nvme", "drivetemp"}
    
    try:
        hwmon_base = "/sys/class/hwmon"
        if not os.path.exists(hwmon_base):
            return result
        
        for folder in os.listdir(hwmon_base):
            folder_path = os.path.join(hwmon_base, folder)
            if not os.path.isdir(folder_path):
                continue
            
            # Read sensor name
            name_file = os.path.join(folder_path, "name")
            if not os.path.exists(name_file):
                continue
            
            with open(name_file, "r") as f:
                sensor_name = f.read().strip()
            
            if sensor_name not in cpu_sensors and sensor_name not in disk_sensors:
                continue
            
            # Read temperature files
            temps = []
            for item in os.listdir(folder_path):
                if item.startswith("temp") and item.endswith("_input"):
                    temp_file = os.path.join(folder_path, item)
                    try:
                        with open(temp_file, "r") as f:
                            temp_milli = int(f.read().strip())
                            temp_c = temp_milli / 1000
                            if 0 < temp_c < 150:  # plausible range
                                temps.append(temp_c)
                    except Exception:
                        pass
            
            if not temps:
                continue
            
            hottest = max(temps)
            if sensor_name in cpu_sensors:
                if result["cpu_temp_c"] is None or hottest > result["cpu_temp_c"]:
                    result["cpu_temp_c"] = round(hottest)
            elif sensor_name in disk_sensors:
                if result["ssd_temp_c"] is None or hottest > result["ssd_temp_c"]:
                    result["ssd_temp_c"] = round(hottest)
    except Exception:
        pass
    
    return result


# --- Power meter data from IM1253B gateway (HTML scraping) ---

POWER_FIELD_MAP = {
    "电压": "voltage_v",
    "电流": "current_a",
    "有功功率": "active_power_w",
    "有功总电量": "total_energy_kwh",
    "功率因数": "power_factor",
    "频率": "frequency_hz",
    "温度": "temperature_c",
    "CO2": "co2_kg",
    "CO2 排放": "co2_kg",
}


def collect_power_data() -> dict[str, Any]:
    """Scrape power meter data from IM1253B gateway HTML page."""
    result = {
        "available": False,
        "error": None,
        "online": False,
        "voltage_v": None,
        "current_a": None,
        "active_power_w": None,
        "total_energy_kwh": None,
        "power_factor": None,
        "frequency_hz": None,
        "temperature_c": None,
        "co2_kg": None,
    }
    if not POWER_URL:
        return result

    try:
        request = urllib.request.Request(
            POWER_URL,
            headers={"User-Agent": "1cat-vllm-dashboard/1.0"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            html = response.read().decode("utf-8", "replace")

        # Check communication status
        if "通信正常" in html:
            result["online"] = True

        # Parse card-based layout: each card has title, value, unit divs
        # Pattern: <div class='title'>电压</div><div class='value'>242.40</div><div class='unit'>V</div>
        card_pattern = re.compile(
            r"""<div\s+class=['"]title['"]\s*>(.*?)</div>\s*"""
            r"""<div\s+class=['"]value['"]\s*>(.*?)</div>\s*"""
            r"""<div\s+class=['"]unit['"]\s*>(.*?)</div>""",
            re.DOTALL,
        )
        matches = card_pattern.findall(html)
        for title, value_str, _unit in matches:
            title = title.strip()
            value_str = value_str.strip()
            for key, field in POWER_FIELD_MAP.items():
                if key in title:
                    try:
                        result[field] = float(value_str)
                    except ValueError:
                        pass
                    break

        result["available"] = True
        if not result["online"] and matches:
            result["online"] = True  # got data = online
    except Exception as exc:
        result["error"] = str(exc)

    return result


# Global energy meter (ported from Strata's energy-meter.mjs)
_energy_meter = {"wh": 0.0, "at": 0.0}


def add_energy(power_w: float, at: float) -> float:
    """Accumulate energy in Wh. Ported from Strata's addEnergy()."""
    global _energy_meter
    dt = min((at - _energy_meter["at"]) / 1000, 5) if _energy_meter["at"] > 0 else 0
    _energy_meter["at"] = at
    if isinstance(power_w, (int, float)) and power_w >= 0 and dt > 0:
        _energy_meter["wh"] += power_w * dt / 3600
    return _energy_meter["wh"]


def get_energy_wh() -> float:
    """Get accumulated energy in Wh."""
    return _energy_meter["wh"]


def collect_strata() -> dict[str, Any]:
    """Poll Strata's /api/monitor endpoint for supplementary metrics."""
    if not STRATA_URL:
        return {"available": False, "error": None}

    try:
        request = urllib.request.Request(
            f"{STRATA_URL}/api/monitor",
            headers={"User-Agent": "1cat-vllm-dashboard/1.0"},
        )
        with urllib.request.urlopen(request, timeout=4) as response:
            if response.status != 200:
                return {"available": False, "error": f"HTTP {response.status}"}
            data = json.loads(response.read().decode("utf-8"))

        hw = data.get("hardware", {})
        return {
            "available": True,
            "error": None,
            "last_poll": datetime.now().astimezone().isoformat(timespec="seconds"),
            "phase": data.get("phase", "unknown"),
            "phaseLabel": data.get("phaseLabel", ""),
            "outputTps": data.get("outputTps", 0),
            "promptTps": data.get("promptTps", 0),
            "queue": data.get("queue", {"running": 0, "waiting": 0}),
            "context": data.get("context", {}),
            "expertCache": data.get("expertCache", {}),
            "hardware": {
                "gpus": hw.get("gpus", []),
                "gpuLoad": hw.get("gpuLoad"),
                "vramUsedGb": hw.get("vramUsedGb"),
                "vramTotalGb": hw.get("vramTotalGb"),
                "ramUsedGb": hw.get("ramUsedGb"),
                "ramTotalGb": hw.get("ramTotalGb"),
                "gpuTempC": hw.get("gpuTempC"),
                "cpuTempC": hw.get("cpuTempC"),
                "ssdTempC": hw.get("ssdTempC"),
                "cpuLoad": hw.get("cpuLoad"),
                "energyWh": hw.get("energyWh"),
                "powerW": hw.get("powerW"),
                "powerLimitW": hw.get("powerLimitW"),
                "pcieRxMbs": hw.get("pcieRxMbs"),
                "diskReadGbs": hw.get("diskReadGbs"),
                "diskWriteMbs": hw.get("diskWriteMbs"),
            },
            "totals": data.get("totals", {}),
            "history": data.get("history", [])[-30:],
            "telemetry": data.get("telemetry", {}),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def option_value(args: list[str], name: str) -> str | bool | None:
    for index, arg in enumerate(args):
        if arg == name:
            if index + 1 < len(args) and not args[index + 1].startswith("--"):
                return args[index + 1]
            return True
        if arg.startswith(f"{name}="):
            return arg.split("=", 1)[1]
    return None


def build_model(models_payload: dict[str, Any], args: list[str]) -> dict[str, Any]:
    models = models_payload.get("data") or []
    first = models[0] if models else {}
    return {
        "id": first.get("id") or option_value(args, "--served-model-name") or "未加载",
        "max_model_len": first.get("max_model_len") or int(option_value(args, "--max-model-len") or 0),
        "root": first.get("root") or option_value(args, "--model"),
        "quantization": option_value(args, "--quantization"),
        "dtype": option_value(args, "--dtype"),
        "tensor_parallel_size": option_value(args, "--tensor-parallel-size"),
        "gpu_memory_utilization": option_value(args, "--gpu-memory-utilization"),
        "max_num_seqs": option_value(args, "--max-num-seqs"),
        "max_num_batched_tokens": option_value(args, "--max-num-batched-tokens"),
        "attention_backend": option_value(args, "--attention-backend"),
    }


def collect_live_throughput() -> dict[str, float] | None:
    if not CONTAINER:
        return None
    result = docker("logs", "--since", "45s", "--tail", "120", CONTAINER, timeout=8)
    raw = f"{result.stdout}\n{result.stderr}"
    clean = ANSI_RE.sub("", raw)
    matches = re.findall(
        r"Avg prompt throughput:\s*([\d.]+)\s*tokens/s,\s*"
        r"Avg generation throughput:\s*([\d.]+)\s*tokens/s",
        clean,
    )
    if not matches:
        return None
    prompt_tps, generation_tps = matches[-1]
    return {
        "prompt_tps": float(prompt_tps),
        "generation_tps": float(generation_tps),
    }


def collect_recent_requests() -> list[dict[str, Any]]:
    """Parse recent engine log lines to build a throughput history table.

    Each engine log line contains a 10-second window average for:
      prompt_tps, generation_tps, running, waiting, kv_cache_pct, prefix_cache_hit_rate.
    We present these as a rolling timeline so the user can see real activity.
    """
    if not CONTAINER:
        return []
    result = docker("logs", "--since", "5m", "--tail", "500", CONTAINER, timeout=10)
    raw = f"{result.stdout}\n{result.stderr}"
    clean = ANSI_RE.sub("", raw)

    # Extract engine stats lines
    engine_pattern = re.compile(
        r'(\d{2}:\d{2}:\d{2}).*?'
        r'Avg prompt throughput:\s*([\d.]+)\s*tokens/s,\s*'
        r'Avg generation throughput:\s*([\d.]+)\s*tokens/s,\s*'
        r'Running:\s*(\d+)\s*reqs,\s*'
        r'Waiting:\s*(\d+)\s*reqs,\s*'
        r'GPU KV cache usage:\s*([\d.]+)%'
    )

    matches = engine_pattern.findall(clean)
    recent = []
    for match in matches[-30:]:
        try:
            time_str = match[0]
            recent.append({
                "time": time_str,
                "prompt_tps": float(match[1]),
                "generation_tps": float(match[2]),
                "running": int(match[3]),
                "waiting": int(match[4]),
                "kv_cache_pct": float(match[5]),
            })
        except (ValueError, IndexError):
            continue

    # Also extract request completion events from APIServer logs
    request_pattern = re.compile(
        r'(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}).*?'
        r'POST /v1/chat/completions HTTP/1\.1.*?(\d{3})'
    )
    request_matches = request_pattern.findall(clean)
    request_count = len(request_matches)

    # Attach request count to the last entry as metadata
    if recent:
        recent[-1]["request_count"] = request_count

    # Accumulate into persistent engine history (deduplicate by time)
    global engine_history, _engine_history_times
    for entry in recent:
        key = entry["time"]
        if key not in _engine_history_times:
            _engine_history_times.add(key)
            engine_history.append(entry)
    # Trim to limit
    if len(engine_history) > ENGINE_HISTORY_LIMIT:
        removed = engine_history[:-ENGINE_HISTORY_LIMIT]
        engine_history = engine_history[-ENGINE_HISTORY_LIMIT:]
        for entry in removed:
            _engine_history_times.discard(entry["time"])

    return recent


def collect_service(args: list[str]) -> tuple[dict[str, Any], dict[str, Any], str]:
    global last_health_check, last_model_check, service_cache, models_payload_cache

    now = time.monotonic()
    metrics_text = ""
    if now - last_health_check >= HEALTH_INTERVAL:
        last_health_check = now
        try:
            status, _body, latency = fetch("/health")
            service_cache = {
                "healthy": status == 200,
                "latency_ms": round(latency, 1),
                "error": None if status == 200 else f"/health 返回 HTTP {status}",
            }
        except Exception as exc:
            service_cache = {"healthy": False, "latency_ms": None, "error": str(exc)}

    if now - last_model_check >= MODEL_INTERVAL or not models_payload_cache:
        last_model_check = now
        try:
            status, body, _latency = fetch("/v1/models")
            if status == 200:
                models_payload_cache = json.loads(body.decode("utf-8"))
            elif not service_cache["error"]:
                service_cache["error"] = f"/v1/models 返回 HTTP {status}"
        except Exception as exc:
            if not service_cache["error"]:
                service_cache["error"] = str(exc)

    try:
        status, body, _latency = fetch("/metrics")
        if status == 200:
            metrics_text = body.decode("utf-8", "replace")
        elif not service_cache["error"]:
            service_cache["error"] = f"/metrics 返回 HTTP {status}"
    except Exception as exc:
        if not service_cache["error"]:
            service_cache["error"] = str(exc)

    return copy.deepcopy(service_cache), build_model(models_payload_cache, args), metrics_text


def calculate_metrics(
    metrics_text: str,
    now: float,
    live_throughput: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    global previous_counter_time, latency_sample_cache

    samples = parse_prometheus(metrics_text)
    request_by_reason: dict[str, float] = {}
    for metric_name, metric_labels, value in samples:
        if metric_name != "vllm:request_success_total":
            continue
        reason = metric_labels.get("finished_reason") or "unknown"
        request_by_reason[reason] = request_by_reason.get(reason, 0.0) + value
    request_stop = request_by_reason.get("stop", 0.0)
    request_length = request_by_reason.get("length", 0.0)
    request_abort = request_by_reason.get("abort", 0.0)
    request_error = request_by_reason.get("error", 0.0)
    counters = {
        "prompt_tokens_total": metric_sum(samples, "vllm:prompt_tokens_total"),
        "generation_tokens_total": metric_sum(samples, "vllm:generation_tokens_total"),
        "iteration_tokens_total": metric_sum(samples, "vllm:iteration_tokens_total_sum"),
        "spec_decode_accepted_tokens_total": metric_sum(
            samples, "vllm:spec_decode_num_accepted_tokens_total"
        ),
        "spec_decode_draft_tokens_total": metric_sum(
            samples, "vllm:spec_decode_num_draft_tokens_total"
        ),
        "requests_total": sum(request_by_reason.values()),
        "requests_stop_total": request_stop,
        "requests_length_total": request_length,
        "requests_abort_total": request_abort,
        "request_errors_total": request_error,
        "ttft_sum": metric_sum(samples, "vllm:time_to_first_token_seconds_sum"),
        "ttft_count": metric_sum(samples, "vllm:time_to_first_token_seconds_count"),
        "tpot_sum": metric_sum(
            samples, "vllm:request_time_per_output_token_seconds_sum"
        ),
        "tpot_count": metric_sum(
            samples, "vllm:request_time_per_output_token_seconds_count"
        ),
        "e2e_sum": metric_sum(samples, "vllm:e2e_request_latency_seconds_sum"),
        "e2e_count": metric_sum(samples, "vllm:e2e_request_latency_seconds_count"),
        "queue_sum": metric_sum(samples, "vllm:request_queue_time_seconds_sum"),
        "queue_count": metric_sum(samples, "vllm:request_queue_time_seconds_count"),
        "prompt_tokens_cached_total": metric_sum(samples, "vllm:prompt_tokens_cached_total"),
        "prompt_tokens_local_compute": metric_sum(samples, "vllm:prompt_tokens_by_source_total", {"source": "local_compute"}),
        "prompt_tokens_local_cache_hit": metric_sum(samples, "vllm:prompt_tokens_by_source_total", {"source": "local_cache_hit"}),
        "prefill_time_sum": metric_sum(samples, "vllm:request_prefill_time_seconds_sum"),
        "prefill_time_count": metric_sum(samples, "vllm:request_prefill_time_seconds_count"),
        "decode_time_sum": metric_sum(samples, "vllm:request_decode_time_seconds_sum"),
        "decode_time_count": metric_sum(samples, "vllm:request_decode_time_seconds_count"),
        "inference_time_sum": metric_sum(samples, "vllm:request_inference_time_seconds_sum"),
        "inference_time_count": metric_sum(samples, "vllm:request_inference_time_seconds_count"),
    }
    elapsed = now - previous_counter_time if previous_counter_time else 0

    def rate(name: str) -> float:
        old = previous_counters.get(name)
        current = counters[name]
        if old is None or elapsed <= 0 or current < old:
            return 0
        return max((current - old) / elapsed, 0)

    def recent_average_ms(sum_name: str, count_name: str) -> float | None:
        old_sum = previous_counters.get(sum_name)
        old_count = previous_counters.get(count_name)
        current_sum = counters[sum_name]
        current_count = counters[count_name]
        if (
            old_sum is None
            or old_count is None
            or current_sum < old_sum
            or current_count <= old_count
        ):
            return None
        return round((current_sum - old_sum) / (current_count - old_count) * 1000, 2)

    def gauge_growth_per_min(name: str, current: float) -> float:
        old = previous_counters.get(name)
        if old is None or elapsed <= 0:
            return 0
        return max((current - old) / elapsed * 60, 0)

    counter_prompt_tps = rate("prompt_tokens_total")
    counter_generation_tps = rate("generation_tokens_total")
    engine_step_tps = rate("iteration_tokens_total")
    spec_decode_accepted_tps = rate("spec_decode_accepted_tokens_total")
    spec_decode_draft_tps = rate("spec_decode_draft_tokens_total")
    if live_throughput is not None:
        prompt_tps = live_throughput["prompt_tps"]
        generation_tps = live_throughput["generation_tps"]
        throughput_source = "vllm_engine_log"
    else:
        prompt_tps = counter_prompt_tps
        generation_tps = counter_generation_tps
        throughput_source = "prometheus_counter"
    request_delta = 0
    if "requests_total" in previous_counters and counters["requests_total"] >= previous_counters["requests_total"]:
        request_delta = int(counters["requests_total"] - previous_counters["requests_total"])

    prefix_queries = metric_sum(samples, "vllm:prefix_cache_queries_total")
    prefix_hits = metric_sum(samples, "vllm:prefix_cache_hits_total")

    # Extract max_model_len from cache_config_info labels if available
    max_model_len = 0
    for metric_name, metric_labels, value in samples:
        if metric_name == "vllm:cache_config_info":
            raw_len = metric_labels.get("max_model_len")
            if raw_len:
                try:
                    max_model_len = int(float(raw_len))
                except (ValueError, TypeError):
                    pass
            break

    kv_cache_usage = round(metric_first(samples, "vllm:kv_cache_usage_perc") * 100, 2)
    kv_cache_growth_per_min = round(
        gauge_growth_per_min("kv_cache_usage", kv_cache_usage), 2
    )
    running_requests = int(metric_first(samples, "vllm:num_requests_running"))
    waiting_requests = int(metric_first(samples, "vllm:num_requests_waiting"))
    throughput_note = "normal"
    if running_requests > 0 and prompt_tps == 0 and generation_tps == 0:
        if engine_step_tps > 0:
            throughput_note = "engine_steps_without_prompt_generation_breakdown"
        elif kv_cache_growth_per_min > 0:
            throughput_note = "kv_cache_growing_without_token_counters"
        else:
            throughput_note = "running_without_new_token_counters"

    fresh_latency = {
        "recent_ttft_ms": recent_average_ms("ttft_sum", "ttft_count"),
        "recent_tpot_ms": recent_average_ms("tpot_sum", "tpot_count"),
        "recent_e2e_ms": recent_average_ms("e2e_sum", "e2e_count"),
        "recent_queue_ms": recent_average_ms("queue_sum", "queue_count"),
    }
    fresh_prefill_ms = recent_average_ms("prefill_time_sum", "prefill_time_count")
    fresh_decode_ms = recent_average_ms("decode_time_sum", "decode_time_count")
    fresh_inference_ms = recent_average_ms("inference_time_sum", "inference_time_count")
    if any(value is not None for value in fresh_latency.values()):
        for key, value in fresh_latency.items():
            if value is not None:
                latency_sample_cache[key] = value
        latency_sample_cache["recent_latency_at"] = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

    metrics = {
        "running_requests": running_requests,
        "waiting_requests": waiting_requests,
        "kv_cache_usage": kv_cache_usage,
        "prompt_tps": round(prompt_tps, 2),
        "generation_tps": round(generation_tps, 2),
        "engine_step_tps": round(engine_step_tps, 2),
        "spec_decode_accepted_tps": round(spec_decode_accepted_tps, 2),
        "spec_decode_draft_tps": round(spec_decode_draft_tps, 2),
        "throughput_source": throughput_source,
        "throughput_note": throughput_note,
        "kv_cache_growth_per_min": kv_cache_growth_per_min,
        "prompt_tokens_total": int(counters["prompt_tokens_total"]),
        "generation_tokens_total": int(counters["generation_tokens_total"]),
        "requests_total": int(counters["requests_total"]),
        "requests_stop_total": int(counters["requests_stop_total"]),
        "requests_length_total": int(counters["requests_length_total"]),
        "requests_abort_total": int(counters["requests_abort_total"]),
        "request_errors_total": int(counters["request_errors_total"]),
        "requests_other_total": int(sum(request_by_reason.values()) - request_stop - request_length - request_abort - request_error),
        "preemptions_total": int(metric_sum(samples, "vllm:num_preemptions_total")),
        "prefix_cache_hit_rate": round((prefix_hits / prefix_queries * 100) if prefix_queries else 0, 2),
        "prompt_tokens_cached_total": int(counters["prompt_tokens_cached_total"]),
        "prompt_tokens_local_compute": int(counters["prompt_tokens_local_compute"]),
        "prompt_tokens_local_cache_hit": int(counters["prompt_tokens_local_cache_hit"]),
        "recent_prefill_ms": fresh_prefill_ms,
        "recent_decode_ms": fresh_decode_ms,
        "recent_inference_ms": fresh_inference_ms,
        "max_model_len": max_model_len,
        **latency_sample_cache,
    }

    history_entry = None
    if previous_counter_time is not None:
        history_entry = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "time": datetime.now().strftime("%H:%M:%S"),
            "prompt_tps": metrics["prompt_tps"],
            "generation_tps": metrics["generation_tps"],
            "throughput_source": metrics["throughput_source"],
            "throughput_note": metrics["throughput_note"],
            "running_requests": metrics["running_requests"],
            "waiting_requests": metrics["waiting_requests"],
            "kv_cache_usage": metrics["kv_cache_usage"],
            "kv_cache_growth_per_min": metrics["kv_cache_growth_per_min"],
            "completed_requests": request_delta,
        }

    counters["kv_cache_usage"] = kv_cache_usage
    previous_counters.update(counters)
    previous_counter_time = now
    return metrics, history_entry


def collect_once() -> None:
    errors = []
    target_error = refresh_target()
    if target_error:
        errors.append(target_error)
    container, metadata = inspect_container()
    try:
        collect_container_stats(container)
    except Exception as exc:
        errors.append(f"容器资源: {exc}")

    try:
        gpus = collect_gpus(container["running"])
    except Exception as exc:
        gpus = []
        errors.append(f"GPU: {exc}")

    # Strata-style enhanced monitoring (direct collection, no external API)
    try:
        # GPU extended metrics (PCIe, fan, clock)
        gpus_extended = collect_gpus_extended(container["running"])

        # System telemetry (CPU load, RAM)
        system = collect_system_telemetry()

        # Temperatures (CPU, SSD)
        temperatures = collect_temperatures()

        # Energy metering
        total_power = sum(g.get("power", 0) for g in gpus_extended if g.get("power"))
        energy_wh = add_energy(total_power, time.time() * 1000)

        # Disk rates (calculate from previous values)
        disk_rates = {}
        if "_disk_read_bytes" in system and "_disk_write_bytes" in system:
            current_time = time.time()
            if hasattr(collect_once, "_prev_disk_read"):
                dt = current_time - collect_once._prev_disk_time
                if dt > 0:
                    read_diff = system["_disk_read_bytes"] - collect_once._prev_disk_read
                    write_diff = system["_disk_write_bytes"] - collect_once._prev_disk_write
                    disk_rates = {
                        "read_mbs": round(read_diff / 1024 / 1024 / dt, 2),
                        "write_mbs": round(write_diff / 1024 / 1024 / dt, 2),
                    }
            collect_once._prev_disk_read = system["_disk_read_bytes"]
            collect_once._prev_disk_write = system["_disk_write_bytes"]
            collect_once._prev_disk_time = current_time

        # Clean up internal fields
        system.pop("_disk_read_bytes", None)
        system.pop("_disk_write_bytes", None)

        strata_data = {
            "available": True,
            "last_poll": datetime.now().astimezone().isoformat(timespec="seconds"),
            "gpus_extended": gpus_extended,
            "system": system,
            "temperatures": temperatures,
            "energy_wh": round(energy_wh, 2),
            "disk_rates": disk_rates,
        }
    except Exception as exc:
        strata_data = {"available": False, "error": f"Strata collection: {exc}"}

    # Power meter data (IM1253B gateway)
    try:
        power_data = collect_power_data()
        # Save power sample to database
        if power_data.get("online") and power_data.get("active_power_w") is not None:
            try:
                save_power_sample(
                    power_data["active_power_w"],
                    power_data.get("total_energy_kwh") or 0
                )
            except Exception as db_exc:
                pass  # DB save failure shouldn't break monitoring
    except Exception as exc:
        power_data = {"available": False, "error": f"电力采集: {exc}", "online": False,
                      "voltage_v": None, "current_a": None, "active_power_w": None,
                      "total_energy_kwh": None, "power_factor": None,
                      "frequency_hz": None, "temperature_c": None, "co2_kg": None}
        errors.append(f"电力采集: {exc}")

    # 模型 / 健康 / 指标直接探测 VLLM_URL，不再依赖容器发现结果
    service, model, metrics_text = collect_service(metadata["cmd"])

    if metadata.get("error"):
        errors.append(metadata["error"])
    if service.get("error"):
        errors.append(f"vLLM: {service['error']}")

    history_entry = None
    if metrics_text:
        try:
            live_throughput = collect_live_throughput()
            metrics, history_entry = calculate_metrics(
                metrics_text, time.monotonic(), live_throughput
            )
            # Sync max_model_len from model info if not found in Prometheus metrics
            if not metrics.get("max_model_len") and model.get("max_model_len"):
                metrics["max_model_len"] = model["max_model_len"]
            try:
                metrics["recent_engine_stats"] = collect_recent_requests()
            except Exception:
                metrics["recent_engine_stats"] = []
        except Exception as exc:
            metrics = initial_state()["metrics"]
            errors.append(f"指标解析: {exc}")
    else:
        metrics = initial_state()["metrics"]
        if model.get("max_model_len"):
            metrics["max_model_len"] = model["max_model_len"]

    with state_lock:
        state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        state["target"] = {"container": CONTAINER or "auto", "vllm_url": VLLM_URL}
        state["container"] = container
        state["service"] = service
        state["model"] = model
        state["gpus"] = gpus
        state["metrics"] = metrics
        state["collector_errors"] = errors[-8:]
        if strata_data is not None:
            state["strata"] = strata_data
        state["power"] = power_data
        state["engine_history"] = engine_history[-ENGINE_HISTORY_LIMIT:]
        if history_entry:
            state["history"].append(history_entry)
            state["history"] = state["history"][-HISTORY_LIMIT:]
            if (
                history_entry["prompt_tps"] > 0
                or history_entry["generation_tps"] > 0
                or history_entry["completed_requests"] > 0
            ):
                state["last_activity_at"] = history_entry["timestamp"]


def poll_loop() -> None:
    while not stop_event.is_set():
        started = time.monotonic()
        try:
            collect_once()
        except Exception as exc:
            with state_lock:
                state["collector_errors"] = [f"采集器异常: {exc}"]
        remaining = max(POLL_INTERVAL - (time.monotonic() - started), 0.2)
        stop_event.wait(remaining)


def get_logs() -> dict[str, Any]:
    if not CONTAINER:
        return {
            "ok": False,
            "log": "目标容器未配置或未自动发现",
            "line_count": 0,
            "filtered_count": 0,
            "error_count": 0,
            "warning_count": 0,
        }
    result = docker("logs", "--tail", str(LOG_LINES), "--timestamps", CONTAINER, timeout=12)
    raw = result.stdout
    if result.stderr:
        raw = f"{raw}\n{result.stderr}" if raw else result.stderr
    clean = ANSI_RE.sub("", raw).strip()
    lines = clean.splitlines() if clean else []
    collector_access = re.compile(
        r'"GET /(?:health|v1/models|metrics) HTTP/1\.1" 200 OK'
    )
    visible_lines = [line for line in lines if not collector_access.search(line)]
    filtered_count = len(lines) - len(visible_lines)
    return {
        "ok": result.returncode == 0,
        "log": "\n".join(visible_lines) or "暂无业务日志",
        "line_count": len(visible_lines),
        "filtered_count": filtered_count,
        "error_count": sum("error" in line.lower() for line in visible_lines),
        "warning_count": sum(
            ("warning" in line.lower() or "warn " in line.lower()) for line in visible_lines
        ),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "1CATDashboard/1.0"

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            self.send_json({"ok": True})
            return
        if path in {"/favicon.svg", "/favicon.ico"}:
            self.send_file(BASE_DIR / "static" / "favicon.svg", "image/svg+xml")
            return
        if path == "/":
            self.send_file(BASE_DIR / "static" / "index.html", "text/html; charset=utf-8")
        elif path == "/app.css":
            self.send_file(BASE_DIR / "static" / "app.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self.send_file(BASE_DIR / "static" / "app.js", "application/javascript; charset=utf-8")
        elif path == "/api/state":
            with state_lock:
                payload = copy.deepcopy(state)
            self.send_json(payload)
        elif path == "/api/logs":
            self.send_json(get_logs())
        elif path == "/api/power-stats":
            try:
                stats = get_power_stats()
                self.send_json(stats)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
        elif path == "/api/power-intervals":
            try:
                data = get_power_intervals()
                self.send_json(data)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        self.send_error(405)

    def send_file(self, path: Path, content_type: str) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> None:
    # Initialize power database
    try:
        init_power_db()
        print("Power database initialized", flush=True)
    except Exception as exc:
        print(f"Power DB init warning: {exc}", flush=True)

    target_error = refresh_target()
    collector = threading.Thread(target=poll_loop, name="collector", daemon=True)
    collector.start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"1CAT vLLM Dashboard: http://{HOST}:{PORT}", flush=True)
    print(f"Target: {CONTAINER} -> {VLLM_URL}", flush=True)
    if target_error:
        print(f"Target discovery warning: {target_error}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
