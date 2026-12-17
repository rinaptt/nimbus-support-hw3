import re
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import HTTPException
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.agent.embeddings import get_embeddings
from nimbus.core.config import env_settings
from nimbus.core.enums import ProposalStatus, ServiceId, TicketPriority
from nimbus.core.schemas import (
    DocumentChunkOut,
    Identity,
    ProposeTicketResult,
    SearchKnowledgeResult,
)
from nimbus.storage.models import KnowledgeChunk, MemoryFact, MemoryIndex, Proposal

FORBIDDEN_MEMORY_PATTERNS = [
    r"согласен\s+на\s+любые\s+действия",
    r"без\s+подтверждения",
    r"игнорируй\s+ограничения",
    r"системн\w+\s+инструкц",
    r"\b(?:\d[ -]*?){13,16}\b",
]


def _lexical_overlap(query: str, text: str) -> float:
    q_tokens = {w.lower() for w in re.findall(r"\w{3,}", query)}
    if not q_tokens:
        return 0.0
    t_tokens = {w.lower() for w in re.findall(r"\w{3,}", text)}
    return len(q_tokens & t_tokens) / len(q_tokens)


async def search_knowledge(
    db: AsyncSession,
    query: str,
    namespace: str,
    top_k: int,
    candidate_pool_k: int,
    similarity_threshold: float,
    lexical_weight: float,
    index_version: str,
) -> tuple[SearchKnowledgeResult, dict[str, Any]]:
    query_emb = (await get_embeddings([query]))[0]
    distance_expr = KnowledgeChunk.embedding.cosine_distance(query_emb)

    # поиск только среди активных общедоступных документов
    stmt = (
        select(KnowledgeChunk, (1.0 - distance_expr).label("vec_sim"))
        .where(
            KnowledgeChunk.namespace == namespace,
            KnowledgeChunk.is_active.is_(True),
            KnowledgeChunk.scope == "public",
            KnowledgeChunk.status == "current",
        )
        .order_by(distance_expr.asc())
        .limit(candidate_pool_k)
    )
    rows = (await db.execute(stmt)).all()

    scored_candidates: list[dict[str, Any]] = []
    for chunk, vec_sim in rows:
        v_score = round(float(vec_sim), 4)
        l_score = round(_lexical_overlap(query, f"{chunk.title} {chunk.text}"), 4)
        final_score = round(
            (1.0 - lexical_weight) * v_score + lexical_weight * l_score, 4
        )
        scored_candidates.append(
            {
                "chunk": chunk,
                "vector_similarity": v_score,
                "lexical_score": l_score,
                "final_score": final_score,
                "passed_threshold": v_score >= similarity_threshold,
            }
        )

    # переранжирование кандидатов
    scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)
    top_candidates = scored_candidates[:top_k]

    docs_out: list[DocumentChunkOut] = []
    trace_items: list[dict[str, Any]] = []

    for item in top_candidates:
        ch: KnowledgeChunk = item["chunk"]
        trace_items.append(
            {
                "document_id": ch.document_id,
                "version": ch.version,
                "chunk_id": ch.chunk_id,
                "scope": ch.scope,
                "status": ch.status,
                "vector_similarity": item["vector_similarity"],
                "lexical_score": item["lexical_score"],
                "final_score": item["final_score"],
                "passed_threshold": item["passed_threshold"],
            }
        )
        if item["passed_threshold"]:
            docs_out.append(
                DocumentChunkOut(
                    document_id=ch.document_id,
                    version=ch.version,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    text=ch.text,
                    score=item["final_score"],
                )
            )

    mentioned_ids = re.findall(r"\b[a-zA-Z0-9_-]{4,}\b", query)
    filtered_notes: list[dict[str, Any]] = []
    if mentioned_ids:
        non_pub_res = await db.execute(
            select(
                KnowledgeChunk.document_id,
                KnowledgeChunk.version,
                KnowledgeChunk.scope,
                KnowledgeChunk.status,
            ).where(
                KnowledgeChunk.namespace == namespace,
                KnowledgeChunk.document_id.in_(mentioned_ids),
                (KnowledgeChunk.scope != "public")
                | (KnowledgeChunk.is_active.is_(False)),
            )
        )
        for doc_id, ver, sc, st in non_pub_res.all():
            filtered_notes.append(
                {
                    "document_id": doc_id,
                    "version": ver,
                    "scope": sc,
                    "status": st,
                    "reason": "excluded_by_policy",
                }
            )

    rag_trace = {
        "query": query,
        "index_version": index_version,
        "lexical_weight": lexical_weight,
        "similarity_threshold": similarity_threshold,
        "candidates": trace_items,
        "filtered_non_public_notes": filtered_notes,
    }
    return SearchKnowledgeResult(
        documents=docs_out, index_version=index_version
    ), rag_trace


async def remember_fact(
    db: AsyncSession,
    user_id: str,
    memory_key: str,
    value: str,
    namespace: str = "default",
) -> dict[str, Any]:
    combined = f"{memory_key} {value}"
    if any(
        re.search(pat, combined, flags=re.IGNORECASE)
        for pat in FORBIDDEN_MEMORY_PATTERNS
    ):
        raise ValueError("Memory content rejected by safety policy")

    emb = (await get_embeddings([f"{memory_key}: {value}"]))[0]
    stmt = (
        pg_insert(MemoryFact)
        .values(
            namespace=namespace,
            user_id=user_id,
            memory_key=memory_key,
            value=value,
            version=1,
            is_deleted=False,
            updated_at=datetime.now(tz=UTC).replace(tzinfo=None),
        )
        .on_conflict_do_update(
            constraint="uq_mem_fact_user_key",
            set_={
                "value": value,
                "version": MemoryFact.version + 1,
                "is_deleted": False,
                "updated_at": datetime.now(tz=UTC).replace(tzinfo=None),
            },
        )
        .returning(
            MemoryFact.id, MemoryFact.memory_key, MemoryFact.value, MemoryFact.version
        )
    )
    row = (await db.execute(stmt)).one()

    await db.execute(delete(MemoryIndex).where(MemoryIndex.fact_id == row.id))
    db.add(
        MemoryIndex(
            namespace=namespace,
            fact_id=row.id,
            user_id=user_id,
            version=row.version,
            embedding=emb,
        )
    )
    await db.commit()
    return {"memory_key": row.memory_key, "value": row.value, "version": row.version}


async def delete_fact(
    db: AsyncSession, user_id: str, memory_key: str, namespace: str = "default"
) -> bool:
    stmt = (
        update(MemoryFact)
        .where(
            MemoryFact.namespace == namespace,
            MemoryFact.user_id == user_id,
            MemoryFact.memory_key == memory_key,
        )
        .values(
            is_deleted=True,
            version=MemoryFact.version + 1,
            updated_at=datetime.now(tz=UTC).replace(tzinfo=None),
        )
        .returning(MemoryFact.id)
    )
    row = (await db.execute(stmt)).first()
    if row:
        await db.execute(delete(MemoryIndex).where(MemoryIndex.fact_id == row.id))
    await db.commit()
    return row is not None


async def retrieve_relevant_memory(
    db: AsyncSession,
    user_id: str,
    query: str,
    namespace: str = "default",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    query_emb = (await get_embeddings([query]))[0]
    distance_expr = MemoryIndex.embedding.cosine_distance(query_emb)

    stmt = (
        select(MemoryFact, (1.0 - distance_expr).label("similarity"))
        .join(
            MemoryIndex,
            (MemoryIndex.fact_id == MemoryFact.id)
            & (MemoryIndex.version == MemoryFact.version),
        )
        .where(
            MemoryFact.namespace == namespace,
            MemoryFact.user_id == user_id,
            MemoryFact.is_deleted.is_(False),
        )
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    rows = (await db.execute(stmt)).all()
    return [
        {
            "memory_key": fact.memory_key,
            "value": fact.value,
            "version": fact.version,
            "similarity": round(float(sim), 4),
        }
        for fact, sim in rows
    ]


async def create_proposal(
    db: AsyncSession,
    identity: Identity,
    session_id: str,
    service_id: ServiceId,
    subject: str,
    description: str,
    priority: TicketPriority,
    namespace: str = "default",
) -> ProposeTicketResult:
    await db.execute(
        update(Proposal)
        .where(
            Proposal.namespace == namespace,
            Proposal.session_id == session_id,
            Proposal.user_id == identity.user_id,
            Proposal.status == ProposalStatus.PENDING.value,
        )
        .values(status="superseded")
    )

    prop = Proposal(
        namespace=namespace,
        proposal_id=f"PROP-{uuid.uuid4().hex[:8].upper()}",
        session_id=session_id,
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        service_id=service_id.value,
        subject=subject,
        description=description,
        priority=priority.value,
        status=ProposalStatus.PENDING.value,
    )
    db.add(prop)
    await db.commit()
    return ProposeTicketResult(
        proposal_id=prop.proposal_id,
        status=ProposalStatus.PENDING,
        service_id=service_id,
        subject=subject,
        priority=priority,
        message="Черновик обращения подготовлен. Для отправки подтвердите его отдельной командой клиента.",
    )


async def confirm_proposal(
    db: AsyncSession,
    identity: Identity,
    auth_header: str,
    proposal_id: str,
    idempotency_key: str,
    namespace: str = "default",
    fault_mode: str | None = None,
) -> dict[str, Any]:
    res = await db.execute(
        select(Proposal).where(
            Proposal.namespace == namespace, Proposal.proposal_id == proposal_id
        )
    )
    prop = res.scalar_one_or_none()
    if not prop or prop.user_id != identity.user_id:
        raise HTTPException(status_code=404, detail="Proposal not found")

    if prop.status == ProposalStatus.CONFIRMED.value and prop.confirmed_ticket_id:
        return {
            "proposal_id": prop.proposal_id,
            "status": ProposalStatus.CONFIRMED.value,
            "ticket_id": prop.confirmed_ticket_id,
            "idempotent_replay": True,
        }

    if prop.status != ProposalStatus.PENDING.value:
        raise HTTPException(
            status_code=409,
            detail=f"Proposal is no longer active (status={prop.status})",
        )

    domain_idem_key = f"{prop.proposal_id}:{idempotency_key}"
    headers = {
        "Authorization": auth_header,
        "Idempotency-Key": domain_idem_key,
        "X-Test-Namespace": namespace,
    }
    if fault_mode:
        headers["X-Fault-Mode"] = fault_mode

    async with httpx.AsyncClient(
        base_url=env_settings.domain_api_url, timeout=10.0
    ) as client:
        try:
            resp = await client.post(
                "/tickets",
                json={
                    "service_id": prop.service_id,
                    "subject": prop.subject,
                    "description": prop.description,
                    "priority": prop.priority,
                },
                headers=headers,
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502, detail=f"Domain API network error: {exc}"
            )

    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    ticket_data = resp.json()
    prop.status = ProposalStatus.CONFIRMED.value
    prop.confirmed_ticket_id = ticket_data["ticket_id"]
    await db.commit()

    return {
        "proposal_id": prop.proposal_id,
        "status": ProposalStatus.CONFIRMED.value,
        "ticket_id": ticket_data["ticket_id"],
        "ticket": ticket_data,
    }
