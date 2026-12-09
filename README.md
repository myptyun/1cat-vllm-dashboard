# 1CAT vLLM 监控面板

通用 vLLM 容器监控面板，基于原 `llama-dashboard` 的功能重新适配 vLLM。
容器名、模型和 vLLM 地址均通过 `.env` 配置；模型更换后面板会通过
OpenAI `/v1/models` 自动显示当前模型。

## 功能

- 精确监控目标容器的运行状态、镜像、运行时长、重启次数
- 容器 CPU 占用核数、整机 CPU 占比、内存、累计网络/块设备 I/O、PID/线程任务数
- 目标容器内全部 NVIDIA GPU 的利用率、显存、温度、功耗
- vLLM `/health` 健康检查与 API 延迟
- OpenAI `/v1/models` 模型名称与最大上下文
- vLLM `/metrics` 请求队列、KV Cache、吞吐、Token 与错误统计
- 请求结束原因拆分，以及采样窗口内 TTFT、TPOT、E2E、队列延迟
- 生成/预填充吞吐和负载历史趋势
- Docker 实时日志、错误/警告计数
- 目标容器启动、停止、重启
- HTTP Basic Auth 登录保护
- 前端无 CDN 依赖，可在断网环境运行

## 当前推荐现场参数

| 参数 | 值 |
| --- | --- |
| 推理服务器 | `10.0.0.134` |
| 目标容器 | `auto`，或手动写实际容器名 |
| vLLM 地址 | `http://10.0.0.134:8000/v1/models` |
| 当前模型 | 自动从 `/v1/models` 读取 |
| 面板默认端口 | `9090` |

服务器 root 密码不属于应用配置，项目中没有保存该密码。

## Docker 部署

在推理服务器执行：

```bash
cd /opt/1cat-vllm-dashboard
cp .env.example .env
nano .env
docker compose up -d --build
docker compose ps
```

必须把 `.env` 中的 `DASHBOARD_PASSWORD` 改为强密码。部署后访问：

```text
http://10.0.0.134:9090/
```

登录用户名默认为 `admin`，密码为 `.env` 中设置的值。

## 常用命令

```bash
# 查看面板状态
docker compose ps

# 查看面板日志
docker compose logs -f --tail=200

# 重新构建
docker compose up -d --build

# 停止并删除面板容器
docker compose down
```

## 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DASHBOARD_PORT` | `9090` | 面板监听端口 |
| `DASHBOARD_USER` | `admin` | 登录用户名 |
| `DASHBOARD_PASSWORD` | 必填 | 登录密码 |
| `TARGET_CONTAINER` | `auto` | 目标容器名；设为 `auto` 时按 vLLM 端口和容器名/镜像自动发现，兼容 host 网络（无端口映射）容器，且永远不会选中面板自身容器 |
| `AUTO_DISCOVER_CONTAINER` | `1` | 是否启用自动发现，`0` 表示关闭 |
| `VLLM_URL` | `http://127.0.0.1:8000` | vLLM API 地址；可填根地址，也可填完整 `/v1/models` 地址 |
| `POLL_INTERVAL` | `3` | 采集间隔，单位秒 |
| `HEALTH_INTERVAL` | `15` | vLLM 健康检查间隔，单位秒 |
| `MODEL_INTERVAL` | `60` | 模型信息刷新间隔，单位秒 |
| `LOG_LINES` | `200` | 日志返回行数 |
| `HISTORY_LIMIT` | `240` | 内存中保留的历史采样数 |

## 安全说明

- `.env` 已加入 `.gitignore`，不要提交真实面板密码。
- 面板为了读取和控制目标容器挂载了 Docker Socket，因此仅应部署在可信服务器。
- 建议通过防火墙限制 `9090` 端口仅允许管理网段访问。
- 控制 API 只接受 `start`、`stop`、`restart`；自动发现到多个候选容器时不会执行控制操作，需要手动指定 `TARGET_CONTAINER`。

## 以后更换模型或容器

如果 vLLM API 仍然监听 `8000` 端口，推荐保持：

```env
TARGET_CONTAINER=auto
VLLM_URL=http://10.0.0.134:8000/v1/models
```

然后重启面板：

```bash
docker compose up -d
```

如果同一台服务器上有多个 vLLM 容器，自动发现会主动停止并提示候选容器。
这时把 `.env` 改成实际容器名即可：

```env
TARGET_CONTAINER=新的容器名
VLLM_URL=http://10.0.0.134:8000/v1/models
```

## 本地测试

```bash
python -m unittest discover -s tests -v
python -m py_compile app.py
```
