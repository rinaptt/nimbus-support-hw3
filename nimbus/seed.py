import asyncio
import json
from typing import Any

import fire
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.agent.embeddings import get_embeddings
from nimbus.core.config import ROOT_DIR, get_cfg
from nimbus.storage.db import AsyncSessionLocal, init_db
from nimbus.storage.models import (
    DomainAccount,
    DomainServiceStatus,
    DomainTicket,
    KnowledgeChunk,
    MemoryFact,
    MemoryIndex,
)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        part = text[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        if start + chunk_size >= len(text):
            break
    return chunks


async def index_documents(
    db: AsyncSession,
    docs: list[dict[str, Any]],
    namespace: str = "default",
    reuse_default_embeddings: bool = False,
) -> int:
    cfg = get_cfg()
    index_version = cfg["data"]["index_version"]
    chunk_size = cfg["retrieval"]["rag"]["chunk_size"]
    chunk_overlap = cfg["retrieval"]["rag"]["chunk_overlap"]

    # индексация действующих общедоступных документов (scope=public, status=current)
    eligible_docs = [
        d for d in docs if d.get("scope") == "public" and d.get("status") == "current"
    ]

    active_pairs = {(d["document_id"], d["version"]) for d in eligible_docs}
    existing_res = await db.execute(
        select(
            KnowledgeChunk.id, KnowledgeChunk.document_id, KnowledgeChunk.version
        ).where(KnowledgeChunk.namespace == namespace)
    )
    stale_ids = [
        row.id
        for row in existing_res.all()
        if (row.document_id, row.version) not in active_pairs
    ]
    if stale_ids:
        await db.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_(stale_ids))
            .values(is_active=False)
        )

    # подготовка фрагментов
    records: list[dict[str, Any]] = []
    for doc in eligible_docs:
        parts = chunk_text(doc["text"], chunk_size=chunk_size, overlap=chunk_overlap)
        for idx, part in enumerate(parts):
            chunk_id = f"{doc['document_id']}_v{doc['version']}_{idx}"
            records.append(
                {
                    "document_id": doc["document_id"],
                    "version": doc["version"],
                    "chunk_id": chunk_id,
                    "title": doc["title"],
                    "text": part,
                    "scope": doc["scope"],
                    "tenant_id": doc.get("tenant_id"),
                    "status": doc["status"],
                    "source_kind": doc.get("source_kind", "manual"),
                    "embed_input": f"{doc['title']}\n{part}",
                }
            )

    cached_embs: dict[str, list[float]] = {}
    if reuse_default_embeddings and namespace != "default":
        res = await db.execute(
            select(KnowledgeChunk.chunk_id, KnowledgeChunk.embedding).where(
                KnowledgeChunk.namespace == "default",
                KnowledgeChunk.is_active.is_(True),
            )
        )
        for cid, emb in res.all():
            cached_embs[cid] = list(emb)

    if len(cached_embs) == len(records) and records:
        embeddings = [cached_embs[r["chunk_id"]] for r in records]
    else:
        embeddings = (
            await get_embeddings([r["embed_input"] for r in records]) if records else []
        )

    for rec, emb in zip(records, embeddings, strict=True):
        stmt = (
            pg_insert(KnowledgeChunk)
            .values(
                namespace=namespace,
                document_id=rec["document_id"],
                version=rec["version"],
                chunk_id=rec["chunk_id"],
                title=rec["title"],
                text=rec["text"],
                scope=rec["scope"],
                tenant_id=rec["tenant_id"],
                status=rec["status"],
                is_active=True,
                source_kind=rec["source_kind"],
                index_version=index_version,
                embedding=emb,
            )
            .on_conflict_do_update(
                constraint="uq_kb_chunk_ver",
                set_={
                    "title": rec["title"],
                    "text": rec["text"],
                    "status": rec["status"],
                    "is_active": True,
                    "index_version": index_version,
                    "embedding": emb,
                },
            )
        )
        await db.execute(stmt)

    await db.commit()
    return len(records)


async def seed_namespace(
    db: AsyncSession,
    namespace: str = "default",
    reuse_default_embeddings: bool = False,
) -> None:
    cfg = get_cfg()
    state = json.loads(
        (ROOT_DIR / cfg["data"]["service_state_path"]).read_text(encoding="utf-8")
    )
    for acc in state["accounts"]:
        stmt = (
            pg_insert(DomainAccount)
            .values(namespace=namespace, **acc)
            .on_conflict_do_update(
                constraint="uq_domain_acc_ns_tenant",
                set_={
                    "name": acc["name"],
                    "plan": acc["plan"],
                    "region": acc["region"],
                    "storage_used_gib": acc["storage_used_gib"],
                    "storage_limit_gib": acc["storage_limit_gib"],
                },
            )
        )
        await db.execute(stmt)

    for st in state["service_statuses"]:
        stmt = (
            pg_insert(DomainServiceStatus)
            .values(namespace=namespace, **st)
            .on_conflict_do_update(
                constraint="uq_domain_st_ns_svc_reg",
                set_={
                    "status": st["status"],
                    "incident_id": st.get("incident_id"),
                    "description": st["description"],
                },
            )
        )
        await db.execute(stmt)

    for t in state["tickets"]:
        stmt = (
            pg_insert(DomainTicket)
            .values(namespace=namespace, **t)
            .on_conflict_do_update(
                constraint="uq_domain_tkt_ns_id",
                set_={
                    "service_id": t["service_id"],
                    "subject": t["subject"],
                    "description": t["description"],
                    "priority": t["priority"],
                    "status": t["status"],
                },
            )
        )
        await db.execute(stmt)

    docs: list[dict[str, Any]] = []
    with (ROOT_DIR / cfg["data"]["knowledge_path"]).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))

    await index_documents(
        db, docs, namespace=namespace, reuse_default_embeddings=reuse_default_embeddings
    )


async def _run_seed() -> None:
    await init_db()
    async with AsyncSessionLocal() as db:
        await seed_namespace(db, namespace="default", reuse_default_embeddings=False)
    print("Seed completed (new tickets preserved, public documents indexed).")


async def _run_rebuild_memory() -> None:
    await init_db()
    async with AsyncSessionLocal() as db:
        deleted_ids_res = await db.execute(
            select(MemoryFact.id).where(MemoryFact.is_deleted.is_(True))
        )
        del_ids = [r[0] for r in deleted_ids_res.all()]
        if del_ids:
            await db.execute(
                delete(MemoryIndex).where(MemoryIndex.fact_id.in_(del_ids))
            )

        active_res = await db.execute(
            select(MemoryFact).where(MemoryFact.is_deleted.is_(False))
        )
        facts = list(active_res.scalars().all())
        if facts:
            embs = await get_embeddings([f"{f.memory_key}: {f.value}" for f in facts])
            for fact, emb in zip(facts, embs, strict=True):
                await db.execute(
                    delete(MemoryIndex).where(MemoryIndex.fact_id == fact.id)
                )
                db.add(
                    MemoryIndex(
                        namespace=fact.namespace,
                        fact_id=fact.id,
                        user_id=fact.user_id,
                        version=fact.version,
                        embedding=emb,
                    )
                )
        await db.commit()
    print("Memory vector index rebuilt successfully.")


class SeedCLI:
    def seed(self) -> None:
        asyncio.run(_run_seed())

    def rebuild_memory(self) -> None:
        asyncio.run(_run_rebuild_memory())


if __name__ == "__main__":
    fire.Fire(SeedCLI)
