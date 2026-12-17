import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from ops_pilot.api.schemas import DiagnoseRequest, ResumeRequest, ThreadStatusResponse
from ops_pilot.config import settings
from ops_pilot.graph.ops_pilot_graph import build_ops_pilot_graph
from ops_pilot.graph.state import make_initial_ops_state
from ops_pilot.memory.compaction import ContextCompactor
from ops_pilot.memory.long_term import LongTermMemoryManager, PGMemoryStore
from ops_pilot.memory.sidecar import AsyncMemorySidecar
from ops_pilot.rag.agentic_rag import AgenticRAGService
from ops_pilot.rag.embeddings import AsyncEmbeddingClient, AsyncRerankClient
from ops_pilot.rag.hybrid_retriever import HybridRetriever
from ops_pilot.rag.query_rewriter import AsyncQueryRewriter
from ops_pilot.rag.vector_store import PGVectorStore

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _extract_pending_interrupt(snap: Any) -> dict[str, Any] | None:
    tasks = getattr(snap, "tasks", ()) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            value = getattr(interrupts[0], "value", None)
            if isinstance(value, dict):
                return value
    return None


async def _stream_graph_events(
    graph: Any,
    input_obj: Any,
    thread_id: str,
    config: dict[str, Any],
    on_finish: Callable[[], None] | None = None,
    memory_sidecar: AsyncMemorySidecar | None = None,
) -> AsyncGenerator[str, None]:
    try:
        yield _format_sse("session", {"thread_id": thread_id})

        interrupted = False

        async for chunk in graph.astream(input_obj, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupted = True
                first = chunk["__interrupt__"][0]
                payload = getattr(first, "value", first)
                yield _format_sse("approval_required", {"thread_id": thread_id, "payload": payload})
                continue
            else:
                for node_name, delta in chunk.items():
                    yield _format_sse(
                        "node_update", {"thread_id": thread_id, "node": node_name, "data": delta}
                    )
        if not interrupted:
            snap = await graph.aget_state(config)
            values = snap.values if snap else {}
            yield _format_sse(
                "done",
                {
                    "thread_id": thread_id,
                    "status": "completed",
                    "device_model": values.get("device_model"),
                    "severity": values.get("severity"),
                    "diagnosis_report": values.get("diagnosis_report"),
                    "citations": list(dict.fromkeys(values.get("citations") or [])),
                    "tool_audit_logs": values.get("tool_audit_logs"),
                    "approval_status": values.get("approval_status"),
                    "execution_result": values.get("execution_result"),
                },
            )
            ns = values.get("namespace")
            if ns and memory_sidecar is not None:
                memory_sidecar.enqueue_turn(
                    namespace=ns,
                    query=str(values.get("query") or ""),
                    report=str(values.get("diagnosis_report") or ""),
                    execution_result=str(values.get("execution_result") or ""),
                )
    except Exception as exc:  # noqa: BLE001
        yield _format_sse("error", {"thread_id": thread_id, "message": str(exc)})
    finally:
        if on_finish is not None:
            on_finish()


def create_app(
    graph: Any | None = None,
    memory_sidecar: AsyncMemorySidecar | None = None,
    memory_store: Any | None = None,
) -> FastAPI:
    resume_locks: dict[str, asyncio.Lock] = {}
    web_index = Path(__file__).resolve().parents[1] / "web" / "index.html"

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None, None]:
        if graph is not None:
            fastapi_app.state.graph = graph
            fastapi_app.state.memory_store = memory_store
            fastapi_app.state.memory_sidecar = memory_sidecar
            yield
            if memory_sidecar is not None:
                await memory_sidecar.drain(timeout=5.0)
            return

        async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
            await checkpointer.setup()
            emb_client = AsyncEmbeddingClient()
            retriever = HybridRetriever(
                store=PGVectorStore(),
                emb_client=emb_client,
                rerank_client=AsyncRerankClient(),
            )
            await retriever.build_bm25_index()
            mem_store = PGMemoryStore()
            mem_manager = LongTermMemoryManager(store=mem_store, emb_client=emb_client)
            sidecar = AsyncMemorySidecar(memory_manager=mem_manager)

            rag_service = AgenticRAGService(
                retriever=retriever,
                rewriter=AsyncQueryRewriter(),
                memory_manager=mem_manager,
                compactor=ContextCompactor(max_tokens=2000, keep_recent_groups=2),
            )
            fastapi_app.state.graph = build_ops_pilot_graph(
                rag_service=rag_service,
                checkpointer=checkpointer,
            )
            fastapi_app.state.memory_store = mem_store
            fastapi_app.state.memory_sidecar = sidecar
            yield
            await sidecar.drain(timeout=5.0)

    fastapi_app = FastAPI(title="OpsPilot-Agent API", version="0.2.0", lifespan=lifespan)
    if graph is not None:
        fastapi_app.state.graph = graph
    fastapi_app.state.memory_sidecar = memory_sidecar
    fastapi_app.state.memory_store = memory_store

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "ops-pilot-agent"}

    @fastapi_app.post("/api/v1/diagnose/stream")
    async def diagnose_stream(req: DiagnoseRequest) -> StreamingResponse:
        thread_id = req.thread_id or f"ops-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
        initial_state = make_initial_ops_state(
            req.query,
            namespace=req.namespace,
            history=req.history,
            max_retries=req.max_retries,
        )
        return StreamingResponse(
            _stream_graph_events(
                fastapi_app.state.graph,
                initial_state,
                thread_id,
                config,
                memory_sidecar=getattr(fastapi_app.state, "memory_sidecar", None),
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @fastapi_app.post("/api/v1/diagnose/resume")
    async def diagnose_resume(req: ResumeRequest) -> StreamingResponse:
        lock = resume_locks.setdefault(req.thread_id, asyncio.Lock())
        if lock.locked():
            raise HTTPException(
                status_code=409,
                detail="该工单正在审批恢复执行中，请勿重复提交",
            )
        await lock.acquire()

        def _release() -> None:
            if lock.locked():
                lock.release()
            if not lock.locked():
                resume_locks.pop(req.thread_id, None)

        try:
            config = {"configurable": {"thread_id": req.thread_id}, "recursion_limit": 20}
            snap = await fastapi_app.state.graph.aget_state(config)
            if not snap or not snap.values:
                raise HTTPException(status_code=404, detail=f"未找到工单会话: {req.thread_id}")
            if not snap.next:
                raise HTTPException(
                    status_code=409,
                    detail="该工单当前不处于待审批挂起状态（可能已完成或重复提交）",
                )
        except BaseException:
            _release()
            raise

        cmd = Command(
            resume={
                "decision": req.decision,
                "edited_args": req.edited_args,
                "reviewer_note": req.reviewer_note,
            }
        )
        return StreamingResponse(
            _stream_graph_events(
                fastapi_app.state.graph,
                cmd,
                req.thread_id,
                config,
                on_finish=_release,
                memory_sidecar=getattr(fastapi_app.state, "memory_sidecar", None),
            ),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @fastapi_app.get("/api/v1/diagnose/{thread_id}", response_model=ThreadStatusResponse)
    async def get_diagnose_status(thread_id: str) -> ThreadStatusResponse:
        config = {"configurable": {"thread_id": thread_id}}
        snap = await fastapi_app.state.graph.aget_state(config)
        if not snap or not snap.values:
            raise HTTPException(status_code=404, detail=f"未找到工单会话: {thread_id}")

        values = snap.values
        pending = _extract_pending_interrupt(snap)
        status = "waiting_approval" if snap.next else "completed"
        return ThreadStatusResponse(
            thread_id=thread_id,
            status=status,
            next_nodes=list(snap.next or ()),
            pending_approval=pending,
            device_model=str(values.get("device_model") or ""),
            severity=str(values.get("severity") or ""),
            diagnosis_report=str(values.get("diagnosis_report") or ""),
            citations=list(dict.fromkeys(values.get("citations") or [])),
            tool_audit_logs=list(values.get("tool_audit_logs") or []),
            approval_status=str(values.get("approval_status") or ""),
            execution_result=str(values.get("execution_result") or ""),
        )

    @fastapi_app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(web_index)

    @fastapi_app.get("/api/v1/memories/{namespace}")
    async def get_memories(namespace: str) -> dict[str, Any]:
        store = getattr(fastapi_app.state, "memory_store", None)
        if store is None:
            return {"namespace": namespace, "count": 0, "memories": []}
        records = await store.list_active(namespace)
        return {
            "namespace": namespace,
            "count": len(records),
            "memories": [r.model_dump() for r in records],
        }

    return fastapi_app


app = create_app()
