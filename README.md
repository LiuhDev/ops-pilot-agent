# OpsPilot-Agent

> **工业/生产系统智能故障诊断与运维编排 Multi-Agent 平台**  
> Built with Python 3.12 · LangGraph 1.3 (Multi-Agent + HITL + Postgres Checkpointer) · FastAPI POST SSE · PostgreSQL (`pgvector` HNSW) · Redis · Hybrid Agentic RAG · Context Compaction · Async Memory Sidecar

<p>
  <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+" height="20" />
  <img src="https://img.shields.io/badge/phase-Phase%202%20MVP-blueviolet.svg" alt="Phase 2 MVP" height="20" />
  <img src="https://img.shields.io/badge/tests-50%20passed%20(0%20API%20cost)-brightgreen.svg" alt="Tests" height="20" />
  <img src="https://img.shields.io/badge/lint-ruff%200%20warnings-success.svg" alt="Ruff" height="20" />
</p>

---

## 项目定位与解决的真实痛点

在工业互联网与离散制造现场（CNC 主轴、冷却泵组、PLC 模拟量回路、变频器、空压机），一线运维排障普遍面临五大生产痛点：
1. **精确编码召回难**：纯向量检索对 `-27648`（PLC 断线溢出码）、`ERR_COOL_04`、`818V`、`4~20mA` 等精确符号与数值极不敏感；
2. **跨设备同名故障混淆**：多台不同型号设备的手册均含“过热排查”章节，简单定长切分极易张冠李戴；
3. **静态手册与实时现场割裂**：仅靠知识库无法读取当下 SCADA 遥测、PLC 通道电流与活跃告警；若将全部原始 JSON 和 RAG 分片塞进全局消息列表，则会引发 Token 爆炸与 Lost in the Middle；
4. **高危写操作失控与长程审批断连**：建停机工单、切换备用泵等写操作绝不能仅靠 Prompt 约束；且人工审批可能跨越数十分钟甚至后端发版重启，手写 `while` 循环无法跨进程恢复；
5. **长程排障上下文失忆与记忆竞态**：长对话压缩容易丢失早期停机红线；同步写长期记忆拖慢响应 3~5 秒，而同车间并发异步写库又极易产生覆写竞态。

**`OpsPilot-Agent`** 面向生产级高可用工程落地设计，当前已完成 **Phase 1（混合 Agentic RAG + 双层记忆引擎）** 与 **Phase 2 MVP（LangGraph 8 节点 Multi-Agent 编排 + 跨进程 HITL 审批 + FastAPI POST SSE + Web 运维控制台 + 异步旁路长期记忆）**，全部核心模块均通过依赖注入解耦并覆盖 **50 项 0 API 成本确定性离线单测**。

---

## 系统全链路架构（Phase 2 MVP）

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  Browser Web Console (GET /, src/ops_pilot/web/index.html)                                  │
│  ├─ POST fetch + ReadableStream + TextDecoder 抗 TCP 分包解析 SSE 实时渲染 8 节点流转状态     │
│  ├─ 高危写操作审批卡片（同意 / 在线编辑 JSON 参数后执行 / 拒绝）+ F5 按 thread_id 断点恢复     │
│  └─ 右上角车间记忆空间切换 + 「🧠 车间记忆」实时查询 (GET /api/v1/memories/{namespace})       │
└──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                               │ POST /api/v1/diagnose/stream & /resume (SSE)
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│  FastAPI 流式编排网关 (src/ops_pilot/api/app.py)                                             │
│  ├─ lifespan 启动期单例复用：AsyncPostgresSaver + BM25Index + HybridRetriever + Sidecar      │
│  ├─ SSE 必配头：Cache-Control: no-cache / Connection: keep-alive / X-Accel-Buffering: no    │
│  ├─ /resume 并发防重：per-thread_id asyncio.Lock + BaseException 抗 CancelledError + 409     │
│  └─ done 帧后 0ms 旁路投递 AsyncMemorySidecar；lifespan 关停期 drain(timeout=5.0) 优雅落盘    │
└──────────────────────────┬─────────────────────────────────────────────┬────────────────────┘
                           │ astream(stream_mode="updates")              │ enqueue_turn() (0ms)
                           ▼                                             ▼
┌────────────────────────────────────────────────────────┐   ┌────────────────────────────────┐
│  LangGraph 8 节点混合状态图 (ops_pilot_graph.py)         │   │  AsyncMemorySidecar            │
│                                                        │   │  ├─ 强引用 _pending_tasks 防 GC │
│                 [1] triage (分诊路由)                    │   │  ├─ done_callback(discard) 防漏 │
│                 /                 \                    │   │  ├─ 锁外并发 LLM 提动态事实      │
│     (qa_only)  /                   \ (full_diagnosis)  │   │  └─ per-namespace asyncio.Lock │
│               ▼                     ▼  (真并行扇出)     │   │      同车间串行 / 跨车间真并发  │
│      knowledge_agent      telemetry_agent ∥ knowledge  │   └───────────────┬────────────────┘
│               │           (只读遥测取证)   (AgenticRAG)  │                   │
│               │                     \       /          │                   ▼
│               │                      ▼     ▼           │   ┌────────────────────────────────┐
│               │                 [4] critic (质检反思)   │   │  PostgreSQL 16 + pgvector      │
│               │                  ├─ 证据不足 -> 打回重查 │   │  ├─ checkpoints (断点/时间旅行)  │
│               │                  └─ 通过               │   │  ├─ kb_chunks (HNSW 54 分片)   │
│               ▼                       ▼                │   │  └─ agent_memories (长期记忆)   │
│         [5] synthesizer (快路径直通 / 遥测+知识联合诊断) │   └────────────────────────────────┘
│                       │                                │
│         (qa_only -> END)                               │
│                       ▼ (full_diagnosis 高危诊断)       │
│         [6] proposal (构造高危工具提案，无副作用)        │
│                       ▼                                │
│         [7] human_approval (幂等 interrupt() 落盘挂起)  │
│                       ▼ Command(resume=approved/edited)│
│         [8] action_executor (网关物理放行或拒绝审计)     │
└────────────────────────────────────────────────────────┘
```

---

## 核心工程亮点与实测数据

### 一、Phase 2：LangGraph Multi-Agent、HITL 跨进程审批与高并发异步工程

#### 1. 混合编排、子 Agent 上下文隔离与快慢路径分流
- **确定性主干 + 局部 LLM 专家节点**：放弃易乱路由/死循环的自由 Supervisor 模式，在 [ops_pilot_graph.py](src/ops_pilot/graph/ops_pilot_graph.py) 用 LangGraph `StateGraph` 固化诊断拓扑；
- **动态并行扇出与成本优化**：
  - `qa_only` 静态问答走单路快路径（`triage → knowledge_agent → synthesizer → END`），**0 次遥测工具调用、跳过二次 LLM 合成与审批**；
  - `full_diagnosis` 现场故障触发**真并行扇出**（`telemetry_agent ∥ knowledge_agent`）并在 `synthesizer` 汇聚交叉印证；
- **子 Agent 上下文隔离**：`telemetry_agent` 与 `knowledge_agent` 绝不共享原始大 `messages` 列表，仅将提炼后的 1~2 行遥测摘要与循证结论通过 `Annotated[..., operator.add]` Reducer 写入各自隔离槽位，大幅降低 Token 消耗并规避 Lost in the Middle。

#### 2. 权限分级工具网关与跨进程重启 HITL 实测
- **物理拦截铁律（[industrial_tools.py](src/ops_pilot/tools/industrial_tools.py)）**：工具按 `TOOL_RISK_REGISTRY` 分为 `read_only`（SCADA 遥测、PLC 通道、活跃告警）与 `high_risk_write`（创建停机工单、切换备用泵）；未传 `approved=True` 调用高危写工具直接由执行网关抛出 `PermissionError` 物理拒绝，不依赖 Prompt 软约束；
- **防重入三节点拆分**：严格遵守 `proposal`（生成提案）→ `human_approval`（纯净幂等 `interrupt()`，前无副作用、不包 `except Exception`）→ `action_executor`（带 `approved=True` 执行或写入拒绝审计）三段拆分；
- **真实 PostgreSQL 跨进程发版重启实测（[scripts/demo_hitl_workflow.py](scripts/demo_hitl_workflow.py)）**：
  - 场景：2 号车间 `VFD-800` 换刀急减速报 `ERR_VFD_09`（实测直流母线 `818.0 V > 800 V`、制动电阻 `OPEN_CIRCUIT`）；
  - 阶段 1：图在 `human_approval` 自动挂起并将完整 `State` 与待审批提案 `create_work_order(priority="P1")` 持久化至 PostgreSQL；
  - 阶段 2：**彻底销毁旧图与数据库连接池（模拟服务重启）**，新进程按 `thread_id` 从 Postgres 恢复断点（`next=('human_approval',)`），值班长提交 `decision="edited"` 将优先级降级为 `P2`（夜班窗口停机检修），系统在不重复执行任何遥测与 RAG 的前提下直接签发工单 **`WO-CEA702 (P2)`** 并落盘全链路审计。

#### 3. POST SSE 流式并发锁与异步旁路长期记忆（`AsyncMemorySidecar`）
- **抗并发穿透与 `CancelledError` 死锁（[app.py](src/ops_pilot/api/app.py)）**：
  - `/api/v1/diagnose/resume` 采用按 `thread_id` 粒度的三段式 `asyncio.Lock`：`lock.locked()` 快速返回 `409 Conflict` → `await lock.acquire()` → 路由校验段使用 `except BaseException: _release(); raise`（防止客户端断连触发继承自 `BaseException` 的 `CancelledError` 导致锁永久泄露）→ 正常分支将释放回调交由 SSE 生成器 `finally:` 块；
  - 响应头强制返回 `X-Accel-Buffering: no`，前端用 `fetch(POST) + ReadableStream + TextDecoder({ stream: true })` 维护持久 `buffer` 按 `\n\n` 拆帧抗 TCP 分包；
- **零阻塞异步旁路记忆（[sidecar.py](src/ops_pilot/memory/sidecar.py)）**：
  - 推完 `done` 帧后 0ms 派发 `asyncio.create_task`，通过强引用集合 `_pending_tasks` 防 Python GC 静默回收 + `add_done_callback(discard)` 防内存泄漏；
  - 锁外并发执行慢 I/O 事实提取（`extract_facts`，纯静态问答返回空列表 0 写入），仅对共享库写路径 `consolidate_and_save` 按 `namespace` 加分区串行锁——单测实证**同车间最大并发 `max=1`（零覆写竞态）、跨车间最大并发 `max=2`（真并发零互阻）**；
  - `lifespan` 停机阶段调用 `await sidecar.drain(timeout=5.0)` 实现 K8s `SIGTERM` 优雅落盘。

---

### 二、Phase 1：混合 Agentic RAG 与长短期记忆实测基准

#### 1. 工业 RAG 20 题 4 模式消融实验（[scripts/eval_rag.py](scripts/eval_rag.py)）
基于 15 份真实感工业运维文档（5 份设备手册含 3 组跨设备过热干扰项 + 10 份历史故障工单，Contextual Chunking 切片 54 条）：

| 检索策略 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency | 关键工程观察 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V1 纯向量** (`bge-m3` HNSW) | 17/20 (85.0%) | 19/20 (95.0%) | 20/20 (100%) | 0.9125 | 1241.7ms | 抓不住 `-27648`（掉至 `#4`）与精确阈值（`#2`） |
| **纯 BM25**（保码工业混合分词） | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100%) | 1.0000 | **0.6ms** | 精确码极强，但遇零词面重叠的产线黑话会 0 召回 |
| **V1.5 混合 RRF**（Vector + BM25） | **18/20 (90.0%)** | **20/20 (100.0%)** | 20/20 (100%) | **0.9500** | 1224.5ms | **几乎零延迟增量**，兼顾语义兜底与精确码拉升 |
| **V2 混合 RRF + BGE-Rerank** | **18/20 (90.0%)** | **20/20 (100.0%)** | 20/20 (100%) | **0.9500** | 3859.6ms | 纠偏 `Q19`（`#2→#1`）；公网 Rerank 增 ~2.6s，生产宜私有化 |

#### 2. 短期记忆摘要压缩（`ContextCompactor`，对标 Claude Code `/compact`，[scripts/demo_compaction.py](scripts/demo_compaction.py)）

| 指标 | 压缩前 | 压缩后 | 收益 / 验证结果 |
| :--- | :---: | :---: | :--- |
| 消息条数 / 估算 Token | 13 条 / 2,456 | **5 条 / 868** | **Token 成本直降 `-64.7%`**（静态 system 前缀不动保 Prompt Cache） |
| 关键事实锚点留存 | 6 项 | **6/6 (100%)** | `MTR-300 / 14:00 / ERR_COOL_04 / 85.6 / 11.2 / -27648` 零丢失 |
| 防失忆钓鱼实测 | 13:20 追问能否停机 | **铁面拒绝停机** | 严格守住 14:00 交货红线，完整复述已排雷事实 |

#### 3. 长期记忆冲突消解与 4 层防幻觉纵深防御
- **Mem0 范式 5 幕实测（[scripts/demo_long_term_memory.py](scripts/demo_long_term_memory.py)）**：完整验证空库 `ADD` 快路径 → 语义重复 `NOOP` 拦截 → 设备升级 `UPDATE` 重算向量 → 红线解除软删除 `DELETE (is_active=FALSE)` → 跨会话 `recall` 零矛盾召回 + `target_id` 防幻觉白名单校验；
- **对抗测试验证 4 层防御（[scripts/demo_agentic_rag.py](scripts/demo_agentic_rag.py)）**：提问虚构设备 *“西门子 `XYZ-9999` 核聚变压缩机报 `ERR_NUKE_99`”* 时，因混入真实领域词，Cross-Encoder Rerank 仍打出 `0.7682` 穿透 `0.45` 数值门控，由第 3 层严苛循证 System Prompt 成功兜底实现**零幻觉诚实拒答**。

---

## 目录结构

```text
ops-pilot-agent/
├── docker-compose.yml                # PostgreSQL 16 (pgvector, 5433) + Redis 7 (6380)
├── pyproject.toml                    # uv + Python 3.12 + Ruff + Pytest 配置
├── data/
│   ├── kb/                           # 15 份工业设备 SOP 手册与历史故障工单
│   └── eval/rag_eval_20.json         # 20 题 4 类工业排障评测集
├── src/ops_pilot/
│   ├── config.py                     # Pydantic Settings 环境配置
│   ├── db.py                         # 异步 PGVector 连接 + kb_chunks / agent_memories 建表
│   ├── rag/
│   │   ├── chunker.py                # Contextual Chunking + 自然句界 Overlap 切片
│   │   ├── embeddings.py             # AsyncEmbeddingClient (bge-m3) + AsyncRerankClient
│   │   ├── vector_store.py           # PGVector HNSW 幂等入库与带过滤向量检索
│   │   ├── hybrid_retriever.py       # 工业保码分词 + BM25 + RRF 融合 + 两阶段漏斗
│   │   ├── query_rewriter.py         # 可控多轮指代消解与口语保码改写
│   │   └── agentic_rag.py            # AgenticRAGService 端到端闭环引擎
│   ├── memory/
│   │   ├── compaction.py             # 短期记忆增量滚动摘要压缩 (/compact)
│   │   ├── long_term.py              # 长期记忆 PG 存储 + Memory Consolidation
│   │   └── sidecar.py                # AsyncMemorySidecar 异步旁路提取 + 分区串行锁 + drain
│   ├── tools/
│   │   └── industrial_tools.py       # 权限分级工业工具箱（read_only vs high_risk_write 物理拦截）
│   ├── graph/
│   │   ├── state.py                  # OpsPilotState (Annotated Reducer) + 初始状态工厂
│   │   ├── minimal_graph.py          # 反思循环 + AsyncPostgresSaver 最小验证图
│   │   ├── investigator_graph.py     # Triage → 并行扇出 (Telemetry ∥ RAG) → Synthesizer 图
│   │   └── ops_pilot_graph.py        # 旗舰 8 节点 Multi-Agent + Critic + HITL 审批完整图
│   ├── api/
│   │   ├── schemas.py                # DiagnoseRequest / ResumeRequest / ThreadStatusResponse
│   │   └── app.py                    # FastAPI POST SSE 网关 + 并发锁 + 记忆端点 + 同源托管
│   └── web/
│       └── index.html                # OpsPilot 暗黑工业运维 Web 控制台（零构建单文件）
├── scripts/                          # 8 个入库、消融评测、断点重启与 HITL 真实联调脚本
└── tests/                            # 10 个测试模块共 50 项 0 API 成本离线确定性单测
```

---

## 快速运行（Quick Start）

### 1. 启动基础设施与安装依赖
```bash
# 启动 PostgreSQL (pgvector, 端口 5433) 与 Redis (端口 6380)
docker compose up -d

# 安装 Python 3.12 依赖
uv sync

# 配置环境变量（填入 DeepSeek 与硅基流动 API Key）
cp .env.example .env

# 幂等切片入库（15 篇文档 -> 54 条分片）
uv run python scripts/ingest_kb.py
```

### 2. 启动 Web 运维控制台（Phase 2 端到端可视化演示）
```bash
uv run uvicorn ops_pilot.api.app:app --reload --port 8000
```
浏览器打开 **`http://127.0.0.1:8000/`** 即可体验：
- 4 个一键预设工业排障场景（含纯问答快路径、双路遥测+RAG 联合诊断、`VFD-800` 高危工单审批）；
- 实时 8 节点 SSE 流转状态栏、`[doc_id]` 溯源引用、只读/写操作工具审计记录；
- 高危写操作弹出可编辑 JSON 审批卡（支持同意 / 改参执行 / 拒绝，以及刷新页面按 `thread_id` 断点恢复）；
- 右上角切换车间命名空间并点击 **「🧠 车间记忆」** 实时查看异步旁路自动沉淀的长期记忆。

### 3. 运行核心专项脚本（CLI 实测）
```bash
# Phase 2 核心实测
uv run python scripts/demo_langgraph_checkpoint.py   # Postgres 跨进程重启与时间旅行回放
uv run python scripts/demo_investigator_graph.py     # 快路径 vs 真并行扇出交叉诊断
uv run python scripts/demo_hitl_workflow.py          # VFD-800 挂起 -> 销毁进程 -> 改参恢复签发工单

# Phase 1 基准评测与记忆实测
uv run python scripts/eval_rag.py                    # 20 题 4 模式 RAG 消融评测报表
uv run python scripts/demo_compaction.py             # 短期记忆 Compaction (-64.7% Token)
uv run python scripts/demo_long_term_memory.py       # 长期记忆 5 幕冲突消解
uv run python scripts/demo_agentic_rag.py            # Agentic RAG 4 场景与对抗防幻觉
```

### 4. 代码检查与离线回归测试（0 API Token 消耗）
```bash
uv run ruff check . && uv run pytest -v
# All checks passed!
# 50 passed in 1.76s
```

---

## 演进路线图（Roadmap）

- [x] **Phase 1（Week 2 ✅）**：PGVector HNSW + Contextual Chunking + BM25 + RRF + BGE-Rerank + Query Rewriter + Context Compaction + Long-Term Memory Consolidation + Agentic RAG 4 层防幻觉闭环 + 27 项离线单测
- [x] **Phase 2（Week 3 ✅）**：LangGraph 8 节点混合 Multi-Agent 编排（动态并行扇出 + 子 Agent 上下文隔离 + Critic 限次质检 + 权限分级网关物理拦截 + 跨进程重启 HITL 审批）+ FastAPI POST SSE + 并发防重锁 + 异步旁路长期记忆（`AsyncMemorySidecar` + 分区串行锁 + 优雅停机）+ 暗黑工业 Web 控制台 + **50 项离线单测全绿**
- [ ] **Phase 3（Week 4）**：异构 **Java Spring Boot** 工业设备/工单服务接入 MCP Gateway（防注入校验 + 幂等键落库）+ 深圳云服务器 Docker Compose + Nginx SSE 公网可演示部署 + Spring AI/LangChain4j 渐进式集成方案
- [ ] **Phase 4（Week 5~6）**：**Langfuse** 全链路可观测 + 50 题自动化 Eval Harness（确定性指标 + LLM-as-a-Judge + Bad Case V1→V2 闭环）+ Redis/ARQ 异步长任务队列 + 多模型熔断降级 + Docker 执行沙箱
