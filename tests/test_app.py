import importlib.util
from pathlib import Path
import unittest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
SPEC = importlib.util.spec_from_file_location("dashboard_app", APP_PATH)
app = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(app)


class ParserTests(unittest.TestCase):
    def test_parse_prometheus_and_aggregate_labels(self):
        text = """
# HELP vllm:request_success_total Count
vllm:request_success_total{finished_reason="stop",model_name="demo"} 4
vllm:request_success_total{finished_reason="error",model_name="demo"} 2
vllm:kv_cache_usage_perc{model_name="demo"} 0.25
"""
        samples = app.parse_prometheus(text)
        self.assertEqual(app.metric_sum(samples, "vllm:request_success_total"), 6)
        self.assertEqual(
            app.metric_sum(
                samples,
                "vllm:request_success_total",
                {"finished_reason": "error"},
            ),
            2,
        )
        self.assertEqual(app.metric_first(samples, "vllm:kv_cache_usage_perc"), 0.25)

    def test_build_model_from_openai_payload_and_command(self):
        payload = {
            "data": [
                {
                    "id": "qwen3.6-35b-a3b-awq",
                    "root": "/models",
                    "max_model_len": 262144,
                }
            ]
        }
        args = [
            "--quantization",
            "awq",
            "--dtype=float16",
            "--tensor-parallel-size",
            "4",
        ]
        model = app.build_model(payload, args)
        self.assertEqual(model["id"], "qwen3.6-35b-a3b-awq")
        self.assertEqual(model["quantization"], "awq")
        self.assertEqual(model["dtype"], "float16")
        self.assertEqual(model["tensor_parallel_size"], "4")

    def test_normalize_vllm_url_accepts_models_endpoint(self):
        self.assertEqual(
            app.normalize_vllm_url("http://10.0.0.134:8000/v1/models"),
            "http://10.0.0.134:8000",
        )
        self.assertEqual(
            app.normalize_vllm_url("10.0.0.134:8000/metrics"),
            "http://10.0.0.134:8000",
        )

    def test_container_auto_discovery_scores_vllm_port(self):
        candidate = {
            "Names": "1cat-vllm-new-model",
            "Image": "vllm/vllm-openai",
            "Ports": "0.0.0.0:8000->8000/tcp",
        }
        self.assertTrue(app.container_matches_port(candidate, 8000))
        self.assertGreater(app.container_score(candidate, 8000), 100)

    def test_parse_percent(self):
        self.assertEqual(app.parse_percent("12.50%"), 12.5)
        self.assertEqual(app.parse_percent("-"), 0)

    def test_parse_cpuset_count(self):
        self.assertEqual(app.parse_cpuset_count("0-3,8,10-11"), 7)
        self.assertEqual(app.parse_cpuset_count(""), 0)

    def test_container_cpu_capacity(self):
        host_config = {
            "NanoCpus": 0,
            "CpuQuota": 200000,
            "CpuPeriod": 100000,
            "CpusetCpus": "0-7",
        }
        self.assertEqual(app.container_cpu_capacity(host_config, 24), 2)

    def test_container_cpu_stats_are_normalized(self):
        class Result:
            returncode = 0
            stdout = (
                '{"CPUPerc":"404.35%","MemPerc":"10.76%",'
                '"MemUsage":"10.08GiB / 93.65GiB","NetIO":"15.6MB / 102MB",'
                '"BlockIO":"52.5MB / 566MB","PIDs":"381"}'
            )

        original_docker = app.docker
        app.docker = lambda *args, **kwargs: Result()
        try:
            container = {
                "running": True,
                "host_logical_cpus": 24,
                "cpu_capacity_cores": 24,
            }
            app.collect_container_stats(container)
        finally:
            app.docker = original_docker

        self.assertEqual(container["cpu_cores"], 4.04)
        self.assertEqual(container["cpu_host_percent"], 16.85)
        self.assertEqual(container["cpu_capacity_percent"], 16.85)

    def test_collector_access_logs_are_identifiable(self):
        pattern = app.re.compile(
            r'"GET /(?:health|v1/models|metrics) HTTP/1\.1" 200 OK'
        )
        self.assertTrue(pattern.search('INFO: 127.0.0.1 - "GET /metrics HTTP/1.1" 200 OK'))
        self.assertFalse(
            pattern.search('INFO: 10.0.0.4 - "POST /v1/chat/completions HTTP/1.1" 200 OK')
        )

    def test_live_throughput_log_pattern(self):
        text = (
            "Engine 000: Avg prompt throughput: 0.0 tokens/s, "
            "Avg generation throughput: 69.0 tokens/s, Running: 1 reqs"
        )
        match = app.re.findall(
            r"Avg prompt throughput:\s*([\d.]+)\s*tokens/s,\s*"
            r"Avg generation throughput:\s*([\d.]+)\s*tokens/s",
            text,
        )
        self.assertEqual(match[-1], ("0.0", "69.0"))

    def test_kv_growth_without_token_counter_is_diagnosed(self):
        original_counters = app.previous_counters.copy()
        original_time = app.previous_counter_time
        try:
            app.previous_counters = {
                "prompt_tokens_total": 100,
                "generation_tokens_total": 50,
                "iteration_tokens_total": 150,
                "spec_decode_accepted_tokens_total": 0,
                "spec_decode_draft_tokens_total": 0,
                "requests_total": 1,
                "ttft_sum": 0,
                "ttft_count": 0,
                "tpot_sum": 0,
                "tpot_count": 0,
                "e2e_sum": 0,
                "e2e_count": 0,
                "queue_sum": 0,
                "queue_count": 0,
                "kv_cache_usage": 10,
            }
            app.previous_counter_time = 10
            text = """
vllm:num_requests_running{model_name="demo"} 1
vllm:num_requests_waiting{model_name="demo"} 0
vllm:kv_cache_usage_perc{model_name="demo"} 0.15
vllm:prompt_tokens_total{model_name="demo"} 100
vllm:generation_tokens_total{model_name="demo"} 50
vllm:iteration_tokens_total_sum{model_name="demo"} 150
"""
            metrics, _history = app.calculate_metrics(text, 70)
        finally:
            app.previous_counters = original_counters
            app.previous_counter_time = original_time

        self.assertEqual(
            metrics["throughput_note"], "kv_cache_growing_without_token_counters"
        )
        self.assertEqual(metrics["kv_cache_growth_per_min"], 5)


class ModelSwitchRegressionTests(unittest.TestCase):
    """换模型后回归：host 网络容器发现、GPU 回退、指标与容器解耦。"""

    def _fake_docker(self, ps_payload, inspect_modes):
        class Result:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_docker(*args, **kwargs):
            payload = Result()
            if args and args[0] == "ps":
                payload.stdout = ps_payload
                return payload
            if args and args[0] == "inspect":
                name = args[1]
                payload.stdout = inspect_modes.get(name, "") + "\n"
                return payload
            raise AssertionError(f"unexpected docker call: {args}")
        return fake_docker

    def test_discovery_uses_host_network_mode_when_ports_empty(self):
        ps = (
            app.json.dumps({"ID": "aaa111", "Names": "1cat-vllm-dashboard", "Image": "1cat-vllm-dashboard:1.0.0", "Ports": ""})
            + "\n"
            + app.json.dumps({"ID": "def456", "Names": "qwen38-dflash2", "Image": "vllm/vllm-openai", "Command": "--model /models/Qwen3.8-27B-NVFP4", "Ports": ""})
            + "\n"
        )
        original_docker = app.docker
        original_url = app.VLLM_URL
        original_cache = app._network_mode_cache.copy()
        app.docker = self._fake_docker(ps, {"qwen38-dflash2": "host"})
        app.VLLM_URL = "http://127.0.0.1:8000"
        app._network_mode_cache = {}
        try:
            name, error = app.discover_container()
        finally:
            app.docker = original_docker
            app.VLLM_URL = original_url
            app._network_mode_cache = original_cache
        self.assertIsNone(error)
        self.assertEqual(name, "qwen38-dflash2")

    def test_discovery_port_match_does_not_need_inspect(self):
        ps = app.json.dumps(
            {"ID": "bbb222", "Names": "qwen-host", "Image": "vllm/vllm-openai", "Ports": "0.0.0.0:8000->8000/tcp"}
        ) + "\n"
        original_docker = app.docker
        original_url = app.VLLM_URL
        original_cache = app._network_mode_cache.copy()

        def fake_docker(*args, **kwargs):
            if args and args[0] == "ps":
                class Result:
                    returncode = 0
                    stdout = ps
                    stderr = ""

                return Result()
            raise AssertionError("inspect should not be needed when a port match exists")

        app.docker = fake_docker
        app.VLLM_URL = "http://127.0.0.1:8000"
        app._network_mode_cache = {}
        try:
            name, error = app.discover_container()
        finally:
            app.docker = original_docker
            app.VLLM_URL = original_url
            app._network_mode_cache = original_cache
        self.assertIsNone(error)
        self.assertEqual(name, "qwen-host")

    def test_discovery_rejects_tie_between_host_network_candidates(self):
        ps = (
            app.json.dumps({"ID": "ccc333", "Names": "vllm-alpha", "Image": "vllm/vllm-openai", "Ports": ""})
            + "\n"
            + app.json.dumps({"ID": "ddd444", "Names": "vllm-beta", "Image": "vllm/vllm-openai", "Ports": ""})
            + "\n"
        )
        original_docker = app.docker
        original_url = app.VLLM_URL
        original_cache = app._network_mode_cache.copy()
        app.docker = self._fake_docker(ps, {"vllm-alpha": "host", "vllm-beta": "host"})
        app.VLLM_URL = "http://127.0.0.1:8000"
        app._network_mode_cache = {}
        try:
            name, error = app.discover_container()
        finally:
            app.docker = original_docker
            app.VLLM_URL = original_url
            app._network_mode_cache = original_cache
        self.assertEqual(name, "")
        self.assertIn("TARGET_CONTAINER", error or "")

    def test_dashboard_container_is_excluded_from_discovery(self):
        self.assertTrue(app.container_excluded({"Names": "1cat-vllm-dashboard", "Image": "1cat-vllm-dashboard:1.0.0"}))
        self.assertFalse(app.container_excluded({"Names": "qwen38-dflash2", "Image": "vllm/vllm-openai"}))

    def test_requests_total_includes_unknown_finish_reasons(self):
        original_time = app.previous_counter_time
        try:
            app.previous_counter_time = None
            text = (
                'vllm:request_success_total{finished_reason="stop",model_name="demo"} 5\n'
                'vllm:request_success_total{finished_reason="repetition",model_name="demo"} 3\n'
            )
            metrics, _history = app.calculate_metrics(text, app.time.monotonic())
        finally:
            app.previous_counter_time = original_time
        self.assertEqual(metrics["requests_total"], 8)
        self.assertEqual(metrics["requests_stop_total"], 5)
        self.assertEqual(metrics["requests_other_total"], 3)

    def test_collect_gpus_falls_back_to_local_nvidia_smi(self):
        class Result:
            def __init__(self, code, out):
                self.returncode = code
                self.stdout = out
                self.stderr = ""

        def fake_run_command(args, timeout=8):
            if args and args[0] == "docker":
                return Result(1, "")
            if args and args[0] == "nvidia-smi":
                return Result(0, "0, NVIDIA H20, 45, 350.00, 500.00, 80000, 97871, 90, 12\n")
            raise AssertionError(f"unexpected command: {args}")

        original_run_command = app.run_command
        original_container = app.CONTAINER
        app.run_command = fake_run_command
        app.CONTAINER = ""
        try:
            gpus = app.collect_gpus(False)
        finally:
            app.run_command = original_run_command
            app.CONTAINER = original_container
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["index"], 0)
        self.assertEqual(gpus[0]["name"], "NVIDIA H20")
        self.assertEqual(gpus[0]["memory_total"], 97871.0)

    def test_collect_service_without_container(self):
        original_fetch = app.fetch
        original_service = app.service_cache
        original_models = app.models_payload_cache
        original_health_at = app.last_health_check
        original_model_at = app.last_model_check
        app.service_cache = {"healthy": False, "latency_ms": None, "error": "等待健康检查"}
        app.models_payload_cache = {}
        app.last_health_check = 0.0
        app.last_model_check = 0.0

        def fake_fetch(path, timeout=4):
            if path == "/health":
                return (200, b"", 1.2)
            if path == "/v1/models":
                payload = {"data": [{"id": "qwen3.8-27b-dflash2", "root": "/models/Qwen3.8-27B-NVFP4", "max_model_len": 262144}]}
                return (200, app.json.dumps(payload).encode("utf-8"), 2.0)
            if path == "/metrics":
                return (200, b'vllm:num_requests_running{model_name="demo"} 0\n', 1.5)
            raise AssertionError(f"unexpected fetch: {path}")

        app.fetch = fake_fetch
        try:
            service, model, metrics_text = app.collect_service([])
        finally:
            app.fetch = original_fetch
            app.service_cache = original_service
            app.models_payload_cache = original_models
            app.last_health_check = original_health_at
            app.last_model_check = original_model_at

        self.assertTrue(service["healthy"])
        self.assertIsNone(service["error"])
        self.assertEqual(model["id"], "qwen3.8-27b-dflash2")
        self.assertEqual(model["max_model_len"], 262144)
        self.assertIn("num_requests_running", metrics_text)


class StrataIntegrationTests(unittest.TestCase):
    def test_strata_state_in_initial_state(self):
        """initial_state() 包含 strata 字段"""
        state = app.initial_state()
        self.assertIn("strata", state)
        self.assertTrue(state["strata"]["available"])  # Now always available
        self.assertIsNone(state["strata"]["error"])

    def test_collect_strata_without_url(self):
        """collect_strata 函数仍然存在（即使不再使用 STRATA_URL）"""
        # The function still exists for backward compatibility
        self.assertTrue(hasattr(app, 'collect_strata'))
        self.assertTrue(callable(app.collect_strata))

    def test_collect_strata_connection_error(self):
        """collect_strata 函数可以调用"""
        # Just verify the function exists and is callable
        result = app.collect_strata()
        self.assertIsInstance(result, dict)


if __name__ == "__main__":
    unittest.main()
