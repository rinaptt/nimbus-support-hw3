import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.agent.embeddings import get_local_model
from nimbus.agent.engine import run_agent_stream
from nimbus.agent.retrieval import confirm_proposal, delete_fact, remember_fact
from nimbus.core.config import env_settings, get_cfg
from nimbus.core.enums import RequestStatus
from nimbus.core.schemas import (
    ChatRequest,
    ConfirmProposalRequest,
    Identity,
    MemoryUpsertRequest,
)
from nimbus.core.security import get_current_identity, get_namespace
from nimbus.storage.db import get_db, init_db
from nimbus.storage.models import AgentRequest, Dialog

_session_locks: dict[str, asyncio.Lock] = {}
_global_sem: asyncio.Semaphore | None = None


def _get_lock(ns: str, session_id: str) -> asyncio.Lock:
    key = f"{ns}:{session_id}"
    if key not in _session_locks:
        _session_locks[key] = asyncio.Lock()
    return _session_locks[key]


def _get_sem(limit: int) -> asyncio.Semaphore:
    global _global_sem
    if _global_sem is None:
        _global_sem = asyncio.Semaphore(limit)
    return _global_sem


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    if env_settings.embedding_mode != "mock":
        await asyncio.to_thread(get_local_model)
    yield


app = FastAPI(title="NimbusDesk Agent API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/deps")
async def health_deps(db: Annotated[AsyncSession, Depends(get_db)]) -> dict:
    cfg = get_cfg()
    out: dict = {
        "agent": "ok",
        "config_version": cfg["config_version"],
        "postgres": "error",
        "pgvector": "error",
        "domain_api": "error",
        "llm": "unconfigured",
    }
    try:
        v = await db.execute(text("SELECT ('[1,0,0]'::vector <=> '[0,1,0]'::vector)"))
        if v.scalar() is not None:
            out["postgres"] = "ok"
            out["pgvector"] = "ok"
    except Exception as exc:
        out["postgres"] = f"error: {exc}"

    try:
        async with httpx.AsyncClient(
            base_url=env_settings.domain_api_url, timeout=3.0
        ) as client:
            r = await client.get("/health")
            if r.status_code == 200:
                out["domain_api"] = "ok"
    except Exception as exc:
        out["domain_api"] = f"error: {exc}"

    if env_settings.llm_api_key and env_settings.llm_api_key != "<your-api-key>":
        try:
            llm = AsyncOpenAI(
                base_url=env_settings.llm_base_url,
                api_key=env_settings.llm_api_key,
                timeout=5.0,
            )
            await llm.models.list()
            out["llm"] = f"ok ({cfg['model']['llm']['name']})"
        except Exception as exc:
            out["llm"] = f"unavailable: {exc}"
    return out


@app.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
    authorization: Annotated[str, Header()],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
):
    cfg = get_cfg()
    req_hash = hashlib.sha256(
        f"{body.session_id}:{body.text}".encode("utf-8")
    ).hexdigest()

    dlg_res = await db.execute(
        select(Dialog).where(
            Dialog.namespace == namespace, Dialog.session_id == body.session_id
        )
    )
    dlg = dlg_res.scalar_one_or_none()
    if dlg and dlg.user_id != identity.user_id:
        raise HTTPException(status_code=403, detail="Dialog belongs to another user")

    if idempotency_key:
        prev_res = await db.execute(
            select(AgentRequest).where(
                AgentRequest.namespace == namespace,
                AgentRequest.user_id == identity.user_id,
                AgentRequest.session_id == body.session_id,
                AgentRequest.idempotency_key == idempotency_key,
            )
        )
        prev = prev_res.scalar_one_or_none()
        if prev:
            if prev.request_hash != req_hash:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key reused with different payload",
                )
            if (
                prev.status == RequestStatus.COMPLETED.value
                and prev.response_text is not None
            ):

                async def replay():
                    yield f"event: start\ndata: {json.dumps({'request_id': prev.request_id, 'replayed': True})}\n\n"
                    yield f"event: text\ndata: {json.dumps({'content': prev.response_text}, ensure_ascii=False)}\n\n"
                    yield f"event: finish\ndata: {json.dumps({'request_id': prev.request_id, 'status': 'completed', 'final_text': prev.response_text, 'trace': prev.trace_json}, ensure_ascii=False)}\n\n"

                return StreamingResponse(replay(), media_type="text/event-stream")
            raise HTTPException(
                status_code=409,
                detail=f"Request already exists in state: {prev.status}",
            )

    lock = _get_lock(namespace, body.session_id)
    if lock.locked():
        raise HTTPException(
            status_code=409, detail="Concurrent request in the same dialog"
        )

    await lock.acquire()

    sem = _get_sem(cfg["runtime"]["budgets"]["max_global_concurrency"])
    try:
        await asyncio.wait_for(sem.acquire(), timeout=2.0)
    except asyncio.TimeoutError:
        lock.release()
        raise HTTPException(status_code=429, detail="Global concurrency limit reached")
    except Exception:
        lock.release()
        raise

    try:
        if not dlg:
            await db.execute(
                pg_insert(Dialog)
                .values(
                    namespace=namespace,
                    session_id=body.session_id,
                    user_id=identity.user_id,
                )
                .on_conflict_do_nothing(constraint="uq_dialog_ns_sess")
            )

        request_id = f"req-{uuid.uuid4().hex[:12]}"
        req_row = AgentRequest(
            namespace=namespace,
            request_id=request_id,
            session_id=body.session_id,
            user_id=identity.user_id,
            idempotency_key=idempotency_key,
            request_hash=req_hash,
            status=RequestStatus.RUNNING.value,
            config_version=cfg["config_version"],
        )
        db.add(req_row)
        await db.commit()
    except Exception:
        sem.release()
        lock.release()
        raise

    async def stream_wrapper():
        status = RequestStatus.FAILED
        final_text = ""
        trace_obj: dict | None = None
        try:
            async for ev in run_agent_stream(
                request=request,
                request_id=request_id,
                session_id=body.session_id,
                user_text=body.text,
                identity=identity,
                auth_header=authorization,
                namespace=namespace,
                db=db,
            ):
                if ev.startswith("event: finish"):
                    payload = json.loads(ev.split("data: ", 1)[1])
                    if payload.get("status") == "completed":
                        status = RequestStatus.COMPLETED
                        final_text = payload.get("final_text", "")
                        trace_obj = payload.get("trace")
                yield ev
        except asyncio.CancelledError:
            status = RequestStatus.CANCELLED
            raise
        except Exception as exc:
            status = RequestStatus.FAILED
            yield f"event: finish\ndata: {json.dumps({'request_id': request_id, 'status': 'failed', 'error': str(exc)}, ensure_ascii=False)}\n\n"
        finally:
            if lock.locked():
                lock.release()
            sem.release()
            if await request.is_disconnected() and status != RequestStatus.COMPLETED:
                status = RequestStatus.CANCELLED
            req_row.status = status.value
            if status == RequestStatus.COMPLETED:
                req_row.response_text = final_text
                req_row.trace_json = trace_obj
            await db.commit()

    return StreamingResponse(stream_wrapper(), media_type="text/event-stream")


@app.get("/requests/{request_id}")
async def get_request(
    request_id: str,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    res = await db.execute(
        select(AgentRequest).where(
            AgentRequest.namespace == namespace,
            AgentRequest.request_id == request_id,
            AgentRequest.user_id == identity.user_id,
        )
    )
    row = res.scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=404, detail="Request not found")
    return {
        "request_id": row.request_id,
        "session_id": row.session_id,
        "status": row.status,
        "config_version": row.config_version,
    }


@app.post("/memory")
async def upsert_memory(
    body: MemoryUpsertRequest,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    try:
        res = await remember_fact(
            db=db,
            user_id=identity.user_id,
            memory_key=body.memory_key,
            value=body.value,
            namespace=namespace,
        )
        return {"status": "saved", "memory": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/memory/{memory_key}")
async def delete_memory(
    memory_key: str,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    ok = await delete_fact(
        db=db, user_id=identity.user_id, memory_key=memory_key, namespace=namespace
    )
    return {"status": "deleted" if ok else "not_found", "memory_key": memory_key}


@app.post("/proposals/{proposal_id}/confirm")
async def confirm_ticket_endpoint(
    proposal_id: str,
    body: ConfirmProposalRequest,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
    authorization: Annotated[str, Header()],
    x_fault_mode: Annotated[str | None, Header(alias="X-Fault-Mode")] = None,
) -> dict:
    return await confirm_proposal(
        db=db,
        identity=identity,
        auth_header=authorization,
        proposal_id=proposal_id,
        idempotency_key=body.idempotency_key,
        namespace=namespace,
        fault_mode=x_fault_mode,
    )
