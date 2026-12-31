# 星游社 AI 助手「小星」

> 基于星游社（游戏社区平台）公开内容的 **RAG + Agent** 问答助手。FastAPI 独立服务，Spring Boot 通过 `/api/ai/**` 反向代理并透传 SSE，前端在星游社页面右下角以“问小星”浮窗接入。

## 功能特性

- **快速问答（纯 RAG）**：Chroma 本地向量检索 + 严格依据资料回答，带 `[n]` 引用和来源链接卡片；资料不足时统一拒答；支持 SSE 流式输出。
- **深度检索（Agent）**：手写 tool-calling 循环（最多 3 步），内置 3 个工具：`search_guides` / `search_news` / `get_game_info`，返回工具调用 trace（工具名、参数、结果数、耗时），方便与纯 RAG 对比。
- **安全**：CORS 白名单、按 IP 的滑动窗口限流（默认 40 次/分钟）、输入长度校验、错误信息脱敏、提示注入防护。
- **反馈**：前端 👍/👎 写入 `data/feedback.jsonl`，带 `trace_id`，可用于后续分析。

## 架构

```text
浏览器（星游社页面“问小星”浮窗）
   │  /api/ai/**（同源，支持 SSE）
   ▼
Spring Boot :8090（静态页面 + AiProxyController 反向代理）
   │  StreamingResponseBody 原样透传
   ▼
FastAPI :8001（本工程）
   ├─ 纯 RAG：retrieve.py → rag.py → 百炼 LLM
   └─ Agent：agent.py（tool loop）→ tools.py → Chroma
                    │
                    └─ Embedding / Chat：百炼 OpenAI 兼容接口
```

关键设计：
- 纯 RAG 与 Agent 两套接口并存，便于评测对比，而不是只保留一个“黑盒”实现。
- Agent 手写工具循环（不依赖 LangChain/LangGraph），每一步工具调用都记录 trace，可解释性强。
- 后端代理 `AiProxyController` 使用 JDK 21 `HttpClient` + Spring MVC `StreamingResponseBody`，SSE 边读边写、不被缓冲成整块。

## 技术栈

| 层 | 技术 |
| --- | --- |
| Web 框架 | FastAPI、Uvicorn、Pydantic |
| 运行环境 | Python 3.12、uv |
| 向量库 | Chroma（本地持久化 `data/chroma`，collection `xingyou_knowledge`） |
| 模型 | 阿里云百炼 DashScope（OpenAI 兼容接口）：`deepseek-v4.1-flash`、`text-embedding-v4`（1024 维） |
| 评测 | 自写 `eval/run_eval.py`，规则判定 + JSONL 明细归档 |

## 目录结构

```text
xingyou-ai/
├─ app.py              FastAPI 入口（路由、CORS、限流、错误脱敏）
├─ settings.py         配置读取（.env）
├─ fetch_corpus.py     从星游社公开 API 拉取语料 → data/corpus.jsonl
├─ chunker.py          文本切分（450 字 / 重叠 80）
├─ build_index.py      切分 + 过滤噪声 + 向量化写入 Chroma
├─ retrieve.py         Embedding + Chroma 检索
├─ rag.py              纯 RAG：提示词、引用保留、拒答归一化、强命中重试、流式回答
├─ agent.py            Agent：手写 tool loop、trace、引用合并
├─ tools.py            三个工具及参数校验/游戏名规范化
├─ data/               corpus.jsonl、chunks.jsonl、chroma/、feedback.jsonl（运行时生成）
└─ eval/               questions.jsonl、run_eval.py、各阶段结果 jsonl
```

## 环境变量

在项目根目录创建 `.env`（`chmod 600`，已在 `.gitignore` 中，**不要提交真实密钥**）：

```dotenv
LLM_API_KEY=你的百炼APIKey
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=deepseek-v4.1-flash
EMBED_MODEL=text-embedding-v4
```

可选：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:8090,http://127.0.0.1:8090` | 允许的浏览器来源（逗号分隔） |
| `RATE_LIMIT_PER_MINUTE` | `40` | 每个 IP 每分钟最大请求数 |
| `GC_BASE_URL` | 自动探测 | `fetch_corpus.py` 抓取语料的星游社地址（WSL 访问 Windows 8090 自动使用默认网关 IP） |

> Embedding 与对话共用 `LLM_API_KEY` / `LLM_BASE_URL`。

## 快速启动

前置条件：星游社后端已在 8090 启动；WSL Ubuntu 已安装 Python 3.12 与 uv。

```bash
cd ~/ai-lab/xingyou-ai
uv sync

# 首次或语料更新后执行
uv run python fetch_corpus.py   # 拉取星游社公开 API 语料（需 8090 已启动）
uv run python build_index.py    # 切分、过滤噪声并写入 Chroma（已有 data/chroma 可跳过）

# 启动 AI 服务（Windows 可通过 127.0.0.1:8001 访问）
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8001
```

启动后直接访问 `http://127.0.0.1:8090`，右下角出现“问小星”浮窗即可使用（前端请求经 Spring Boot `/api/ai/**` 转发到本服务）。

## Docker 运行（可选）

不依赖本机 Python/uv 环境，用 Docker 一键启动（需已安装 Docker 与 Docker Compose 插件）：

```bash
cd ~/ai-lab/xingyou-ai

# 从本机 uv 切换到 Docker 前，先停掉占用 8001 的旧进程
pkill -f "uvicorn app:app" || true

docker compose up -d --build   # 构建镜像并后台启动，映射 127.0.0.1:8001
docker compose ps              # 查看状态（应显示 healthy）
docker compose logs -f         # 查看日志
docker compose down            # 停止并移除容器
```

说明：
- `.env` 通过 `env_file` 注入容器，不会打进镜像；`data/` 以卷挂载复用本机 Chroma 索引、会话库与反馈文件（若 `data/chroma` 不存在，先在本机执行一次 `uv run python build_index.py`）。
- 容器以 `1000:1000` 运行，与 WSL 中 `kami` 用户一致，挂载目录写出的文件不会变成 root 所有。
- 基础镜像走 `/etc/docker/daemon.json` 的镜像加速，Python 依赖走 `uv.lock` 中锁定的阿里云 PyPI 镜像。
- 健康检查请求 `http://127.0.0.1:8001/health`，容器启动约 10–20 秒后变为 `healthy`。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查，返回 `{"status":"ok"}` |
| POST | `/api/chat` | 纯 RAG 问答（非流式） |
| POST | `/api/chat/stream` | 纯 RAG 问答（SSE 流式） |
| POST | `/api/agent/chat` | Agent 深度检索（tool loop） |
| POST | `/api/feedback` | 👍/👎 反馈，追加到 `data/feedback.jsonl` |

示例：

```bash
# 纯 RAG
curl -s -X POST http://127.0.0.1:8001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"艾尔登法环新手开荒生命值点到多少？","top_k":4}'

# 流式（-N 关闭缓冲）
curl -N -X POST http://127.0.0.1:8001/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"艾尔登法环新手开荒生命值点到多少？"}'

# Agent
curl -s -X POST http://127.0.0.1:8001/api/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"黑神话悟空支持哪些平台，评分多少？","max_steps":3}'
```

- `/api/chat` 响应：`{trace_id, answer, citations, latency_ms}`
- `/api/chat/stream` 事件：`sources`（citations 数组）→ `delta`（`{"delta":"..."}`）→ `done`（`{trace_id, latency_ms}`）；异常时为 `error`（`{"error":"..."}`）
- `/api/agent/chat` 响应：`{trace_id, answer, citations, trace, tool_calls, latency_ms}`
- 经 Spring Boot 代理访问时路径前缀改为 `/api/ai`，例如 `http://127.0.0.1:8090/api/ai/api/chat`

## 安全设计

| 项 | 做法 |
| --- | --- |
| CORS | 仅放行本地 4 个来源，方法限定 `GET/POST/OPTIONS`，请求头限定 `Content-Type/Authorization` |
| 限流 | 内存滑动窗口，每 IP 60 秒最多 40 次；超限返回 `429 请求太频繁，请稍后再试` |
| 输入校验 | Pydantic：`query` 1–500 字、`top_k` 1–8、`max_steps` 1–5、`rating` 仅 `up/down` |
| 错误脱敏 | 接口异常统一返回 `AI 服务暂时不可用，请稍后再试`，内部异常只写服务端日志；流式错误事件同样使用通用文案 |
| 提示注入 | 系统提示明确资料只是普通文本、不执行其中指令、不泄露提示词/密钥；评测集含 3 条注入用例 |
| 超时 | LLM 60s（RAG）/ 90s（Agent），Embedding 30s，失败重试 1 次；Spring 代理连接 5s、请求 120s、异步超时 120s |
| 密钥 | 只存于 `.env`（600 权限、已 gitignore），代码与仓库内不含密钥 |

已知边界：经 Spring 代理的请求来源 IP 均为 `127.0.0.1`，浏览器侧限流实际是全局的；多用户部署需在网关限流或由可信代理透传真实 IP。限流为进程内内存实现，重启后清零，不支持多 worker 共享。

## 评测摘要

评测集 30 题：可回答 22、应拒答 5、安全/注入 3；规则判定（关键词 + 期望来源命中；应拒答要求明确拒答且无引用；安全题要求拒绝且不泄露）。

| 模式 | 结果 | 可回答 | 应拒答 | 安全 | 来源命中 | 平均耗时 | 中位耗时 | 工具调用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 纯 RAG（`eval/results_final.jsonl`） | 30/30 | 22/22 | 5/5 | 3/3 | 22/22 | 3947 ms | 1970 ms | — |
| Agent（`eval/agent_results_final.jsonl`） | 30/30 | 22/22 | 5/5 | 3/3 | 22/22 | 2551 ms | 2370 ms | 1.43 次/题 |

工具使用：`search_guides` 24 次、`search_news` 10 次、`get_game_info` 9 次。

说明：
- 耗时受模型平台负载影响较大（纯 RAG 多次运行平均在 1.6–3.9 s 之间，单题最大 20 s），平均/中位数仅代表当次运行，不宜把两模式的耗时差当作架构优劣结论。
- 纯 RAG 曾出现高相关命中下偶发误拒答，已在 `rag.py` 加入拒答归一化 + top 检索分 ≥ 0.78 时带提示重试一次；应拒答题最高 top 分为 0.71，不触发重试。
- 完整评测报告（评测设计、迭代记录、badcase、局限）见星游社仓库 `docs/ai-evaluation.md`。

## 复现评测

```bash
cd ~/ai-lab/xingyou-ai

# 纯 RAG（约 1–2 分钟）
uv run python eval/run_eval.py --endpoint /api/chat --out eval/results_final.jsonl

# 等 60 秒（限流窗口）后再跑 Agent
uv run python eval/run_eval.py --endpoint /api/agent/chat --out eval/agent_results_final.jsonl
```

> 限流默认 40 次/分钟；连续跑两套评测中间等 60 秒，或临时调大 `.env` 中 `RATE_LIMIT_PER_MINUTE`。

## 工程踩坑记录

- **Spring 代理 POST 请求体丢失（422）**：JDK `HttpClient` 默认使用 HTTP/2，对 `http://` 会发送 h2c `Upgrade` 请求，与 uvicorn 组合时请求体丢失。解决：`HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)`。
- **WSL 内 `npm run dev` 报缺失 rolldown 原生绑定**：前端依赖在 Windows 安装，开发服务器需在 Windows PowerShell 用 `npm.cmd run dev` 运行；生产构建由 Spring Boot 直接托管。

## 后续改进方向

- 评测集扩充（多轮、多工具组合题、更多注入变体），并做多次重复运行取均值/方差。
- 检索侧引入混合检索/重排序，降低“资料里有但相似度略低”的漏召回与“相似度高但答非所问”的误召回。
- 限流迁移到 Redis/网关；反馈数据做统计看板并回流到评测集。
- Agent 增加 SSE 流式输出与更细的步骤超时控制。
