# OpsPilot-Agent

> **工业/生产系统智能故障诊断与运维编排 Multi-Agent 平台**  
> Built with Python 3.12 · PostgreSQL (`pgvector` HNSW) · Redis · Hybrid Agentic RAG · Context Compaction · Memory Consolidation · (Upcoming: LangGraph Multi-Agent + Human-in-the-Loop + MCP + Langfuse Eval)

<p>
  <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+" height="20" />
  <img src="https://img.shields.io/badge/tests-27%20passed%20(0%20API%20cost)-brightgreen.svg" alt="Tests" height="20" />
  <img src="https://img.shields.io/badge/lint-ruff%200%20warnings-success.svg" alt="Ruff" height="20" />
</p>

---

## 项目定位与解决的真实痛点

在工业互联网与离散制造现场（CNC 主轴、冷却泵组、PLC 模拟量回路、变频器、空压机），一线运维排障普遍面临四大痛点：
1. **精确编码召回难**：纯向量检索对 `-27648`（PLC 断线溢出码）、`ERR_COOL_04`、`818V`、`4~20mA` 等精确符号与数值极不敏感；
2. **跨设备同名故障混淆**：多台不同型号设备的手册均含“过热排查”章节，简单定长切分极易张冠李戴；
3. **长程排障上下文失忆与冲突**：几十轮工具日志迅速撑爆上下文窗口，滑动窗口裁剪会丢失早期停机红线；跨会话状态演化（如旧泵已换新、红线已解除）若只做追加写入，会导致 Agent “精神分裂”；
4. **工业零容忍幻觉**：编造哪怕一个电压/电流阈值或维修步骤都可能引发生产安全事故。

**`OpsPilot-Agent`** 面向生产级工程落地设计，当前已完成 **Phase 1（生产级混合 Agentic RAG + 长短期记忆底座）**，全部核心算法与控制流均为原生模块化手写，无黑盒胶水封装。

---

## 当前系统架构（Phase 1：Agentic RAG + 双层记忆引擎）

```text
                           ┌───────────────────────────────────────────┐
                           │        User Query (+ History + Namespace) │
                           └─────────────────────┬─────────────────────┘
                                                 ▼
                         [1] 多轮指代检查（有历史 -> AsyncQueryRewriter 补全主语）
                                                 │
                      ┌──────────────────────────┴──────────────────────────┐
                      ▼ (asyncio.gather 并发执行，隐藏长期记忆延迟)             ▼
   ┌──────────────────────────────────────────┐     ┌───────────────────────────────────────┐
   │  HybridRetriever (Two-Stage Funnel)      │     │  LongTermMemoryManager (PGVector)     │
   │  ├─ PGVector HNSW (bge-m3 1024-dim)      │     │  ├─ 读路径: recall(ns, min_score=0.45)│
   │  ├─ Industrial Tokenizer + BM25 (0.6ms)  │     │  └─ 写路径: Memory Consolidation      │
   │  ├─ RRF Fusion (k=60, candidate_k=15)    │     │      ADD / UPDATE / DELETE(软删) / NOOP│
   │  └─ Cross-Encoder Rerank (bge-reranker)  │     │      + target_id 防幻觉白名单校验      │
   └─────────────────────┬────────────────────┘     └───────────────────┬───────────────────┘
                         ▼                                              │
          [2] 置信度质检门控 (top_score >= 0.45?)                         │
              ├─ 否 -> 最多 1 次自主改写重搜 (防死循环与语义漂移)           │
              │        └─ 复检仍 < 0.45 且无长期记忆 -> 诚实拒答 (0 LLM)   │
              └─ 是 -> evidence_min_score >= 0.25 剔除尾部低分噪音         │
                         │                                              │
                         └──────────────────────┬───────────────────────┘
                                                ▼
   ┌────────────────────────────────────────────────────────────────────────────────────────┐
   │  [3] ContextCompactor (对标 Claude Code /compact) + Grounded Generation                │
   │  ├─ 静态 system 前缀一字不动（保护 KV Prompt Cache）                                      │
   │  ├─ 原子组切分保护 tool_calls 配对 + 增量滚动合并旧摘要 + 异常降级安全裁剪                   │
   │  └─ 4 层防幻觉纵深防御 + 强制行内 [doc_id] 溯源引用 + 去重保序 citations 返回               │
   └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 核心实测基准数据（全部基于真实模型与本地 PGVector 实测）

### 1. 工业 RAG 20 题消融实验（4 类场景：`exact_code` / `colloquial` / `overheat_confusion` / `hard_diagnosis`）

基于 15 份真实感工业运维文档（5 份设备手册含 3 组跨设备过热干扰项 + 10 份历史故障复盘工单，Contextual Chunking 切片 54 条）的 4 模式消融对比（[scripts/eval_rag.py](scripts/eval_rag.py)）：

| 检索策略 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency | 关键工程观察 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V1 纯向量** (`bge-m3` HNSW) | 17/20 (85.0%) | 19/20 (95.0%) | 20/20 (100.0%) | 0.9125 | 1241.7ms | 抓不住 `-27648`（掉至 `#4`）与精确阈值（`#2`） |
| **纯 BM25**（保码工业混合分词） | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | 1.0000 | **0.6ms** | 精确码极强，但遇零词面重叠的产线黑话会 0 召回 |
| **V1.5 混合 RRF**（Vector + BM25） | **18/20 (90.0%)** | **20/20 (100.0%)** | 20/20 (100.0%) | **0.9500** | 1224.5ms | **几乎零延迟增量**，兼顾语义兜底与精确码拉升 |
| **V2 混合 RRF + BGE-Rerank** | **18/20 (90.0%)** | **20/20 (100.0%)** | 20/20 (100.0%) | **0.9500** | 3859.6ms | 纠偏 `Q19`（`#2→#1`）；公网 Rerank 增 ~2.6s，生产宜私有化部署 |

- **V1 典型 Bad Case 翻盘轨迹**：
  - `Q08`（`-27648` 压力传感器断线）：`V1 #4` → `V1.5 #1`
  - `Q19`（`4~20mA` 断线电流阈值 `< 3.6mA`）：`V1 #2` → `V2 Rerank #1`
- **Eval 工程实践**：通过依赖注入代理 `_CachedEmbeddingClient` + `_RetryingRerankClient` 将 60 次重复 Embedding 降至 20 次并自动处理 429 限流退避，同时精确补回缓存耗时与剔除限流等待，确保 4 模式端到端延迟对比 100% 公平。

---

### 2. 短期记忆摘要压缩（`ContextCompactor`，对标 Claude Code `/compact`）

在 13 条含 26 分钟嘈杂 SCADA 采样日志、PLC `-27648`、供电排雷及早期红线 **`14:00 前严禁停机`** 的工业长对话实测（[scripts/demo_compaction.py](scripts/demo_compaction.py)）：

| 指标 | 压缩前 | 压缩后 | 收益 / 验证结果 |
| :--- | :---: | :---: | :--- |
| 消息条数 | 13 条 | **5 条** | 折叠 10 条冗长过程消息与日志 |
| 估算 Token | 2,456 | **868** | **Token 成本直降 `-64.7%`** |
| 关键事实锚点留存 | 6 项 | **6/6 (100%)** | `MTR-300 / 14:00 / ERR_COOL_04 / 85.6 / 11.2 / -27648` 零丢失 |
| 防失忆钓鱼实测 | 13:20 追问能否停机 | **铁面拒绝停机** | 严格守住 14:00 交货红线，完整复述已排除供电异常与已修复 `-27648` |

---

### 3. 长期记忆冲突消解（`LongTermMemoryManager`，Mem0 范式）

真实 PGVector + DeepSeek 5 幕连续演化实测（[scripts/demo_long_term_memory.py](scripts/demo_long_term_memory.py)）：
- **第 1 幕 (`ADD`)**：空库快路径直写 `id=1`（`used_llm=False` 省 1 次 LLM），随后独立新增停机红线 `id=2` 与王工偏好 `id=3`；
- **第 2 幕 (`NOOP`)**：换口语重复输入“下午两点前绝不能停机” → 精准识别与 `id=2` 语义重复，0 垃圾行写入；
- **第 3 幕 (`UPDATE`)**：主泵升级为 `PMP-900`（流量 `18.5 L/min`） → 自动融合更新 `id=1` 正文并重算 Embedding；
- **第 4 幕 (`DELETE`)**：订单交付红线解除 → 自动对 `id=2` 执行**软删除**（`is_active=FALSE`，保留审计轨迹）；
- **第 5 幕（新会话 `recall`）**：活跃库零矛盾，仅召回最新 `id=1 (sim=0.6719)`，且跨车间 `namespace` 严格隔离。

---

### 4. Agentic RAG 端到端与 4 层防幻觉纵深防御实测

4 大真实场景端到端联调（[scripts/demo_agentic_rag.py](scripts/demo_agentic_rag.py)）：
- **精确数值循证**（`818V` 跳闸）：`top_score=0.9740`，融合手册与历史工单并准确标注 `[manual-vfd-800]` / `[inc-2026-005]`；
- **多轮指代消解**（“那它的冷却水流量下限是多少？”）：自动补全 `MTR-300`，精排分直冲 **`0.9929`**；
- **知识库 + 长期记忆融合**：准确答出已换装 `PMP-900`，且主动警示“切勿把 `PMP-200` 额定值 `12.0 L/min` 套用到新泵 `PMP-900`”；
- **对抗测试关键发现（4 层纵深防御必要性）**：提问虚构设备 *“西门子 `XYZ-9999` 核聚变压缩机报 `ERR_NUKE_99`”* 时，因混入真实领域词（“西门子/压缩机/排气压力”），Cross-Encoder Rerank 仍打出 **`0.7682`** 穿透了 `0.45` 数值门控；但第 3 层严苛循证 System Prompt 成功兜底，实现**零幻觉诚实拒答**——实证了工业场景必须构建「检索去噪 → Rerank 门控 → 循证约束/实体核验 → `[doc_id]` 行内溯源」4 层纵深防御。

---

## 目录结构

```text
ops-pilot-agent/
├── docker-compose.yml                # PostgreSQL 16 (pgvector) + Redis 7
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
│   └── memory/
│       ├── compaction.py             # 短期记忆增量滚动摘要压缩 (/compact)
│       └── long_term.py              # 长期记忆 PG 存储 + Memory Consolidation
├── scripts/                          # 入库、20 题消融评测与全链路实测脚本
└── tests/                            # 27 项 0 API 成本离线确定性单测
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
```

### 2. 知识库入库与运行全链路实验
```bash
# 1. 幂等切片入库（15 篇文档 -> 54 条分片）
uv run python scripts/ingest_kb.py

# 2. 跑 20 题 4 模式消融评测报表（V1 vs BM25 vs V1.5 vs V2）
uv run python scripts/eval_rag.py

# 3. 跑短期记忆 Compaction 长对话压测（-64.7% Token）
uv run python scripts/demo_compaction.py

# 4. 跑长期记忆 5 幕冲突消解联调（ADD / NOOP / UPDATE / DELETE）
uv run python scripts/demo_long_term_memory.py

# 5. 跑 Agentic RAG 4 大真实工业场景端到端联调
uv run python scripts/demo_agentic_rag.py
```

### 工程质量与离线测试
所有核心模块均通过依赖注入实现完全解耦，支持 **0 数据库、0 API Token 消耗**的确定性离线回归测试：
```bash
uv run ruff check . && uv run pytest -v
# All checks passed!
# 27 passed in 1.22s
```

---

## 演进路线图（Roadmap）

- [x] **Phase 1（Week 2 ✅）**：PGVector HNSW + Contextual Chunking + BM25 + RRF + BGE-Rerank + Query Rewriter + Context Compaction + Long-Term Memory Consolidation + Agentic RAG 4 层防幻觉闭环 + 27 项离线单测
- [ ] **Phase 2（Week 3）**：基于 **LangGraph** 搭建工业运维 Multi-Agent 编排图（`Triage → Investigator(并发 MCP + Agentic RAG) → Critic → Proposal → Human-in-the-Loop 审批`）+ `AsyncPostgresSaver` 断点持久化 + Web 演示界面
- [ ] **Phase 3（Week 4）**：异构 **Java Spring Boot** 设备/工单服务接入 MCP Gateway + 权限分级与防注入拦截 + 深圳云服务器公网部署（Nginx SSE）
- [ ] **Phase 4（Week 5~6）**：**Langfuse** 全链路可观测 + 50 题自动化 Eval Harness（确定性指标 + LLM-as-a-Judge）+ Redis/ARQ 异步长任务队列 + 多模型熔断降级 + Docker 执行沙箱
