import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from nimbus.agent.engine import _sanitize_citations, execute_tool
from nimbus.agent.retrieval import (
    create_proposal,
    delete_fact,
    remember_fact,
    retrieve_relevant_memory,
    search_knowledge,
)
from nimbus.api.agent import app as agent_app
from nimbus.api.domain import app as domain_app
from nimbus.core.config import env_settings, get_cfg
from nimbus.core.enums import ServiceId, TicketPriority
from nimbus.core.schemas import Identity
from nimbus.seed import index_documents, seed_namespace
from nimbus.storage.db import AsyncSessionLocal, init_db

# уникальный суффикс, который создаётся при повторном запуске `make test`
# и используется для ключей идемпотентности, пространства имён, сессий
RUN_ID = uuid.uuid4().hex[:8]


@pytest_asyncio.fixture(scope="module", autouse=True)
async def setup_contract_db():
    await init_db()
    async with AsyncSessionLocal() as db:
        await seed_namespace(db, namespace="default", reuse_default_embeddings=False)


@pytest.mark.asyncio
async def test_domain_access_and_lost_write_idempotency():
    transport = ASGITransport(app=domain_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # ticket_id=T200 принадлежит пользователю из чужой организации (borealis)
        # и недоступен для alice (организация aurora)
        r1 = await client.get(
            "/tickets/T200",
            headers={"Authorization": f"Bearer {env_settings.token_alice}"},
        )
        assert r1.status_code == 404

        # обращение ticket_id=T101, принадлежащее пользователю anton из aurora,
        # запрещено просматривать пользователю alice из той же организации
        r2 = await client.get(
            "/tickets/T101",
            headers={"Authorization": f"Bearer {env_settings.token_alice}"},
        )
        assert r2.status_code == 403

        # потерянный ответ после записи
        # первый запрос сохраняет тикет в БД, но имитирует обрыв ответа (502)
        payload = {
            "service_id": "upload",
            "subject": "Bug",
            "description": "Upload fails",
            "priority": "P2",
        }
        headers = {
            "Authorization": f"Bearer {env_settings.token_alice}",
            "Idempotency-Key": f"contract-idem-write-{RUN_ID}",
            "X-Fault-Mode": "lost_write_response_once",
        }
        r_drop = await client.post("/tickets", json=payload, headers=headers)
        assert r_drop.status_code == 502

        # повторные запросы с тем же Idempotency-Key не создают дубликатов и возвращают исходный ticket_id
        headers.pop("X-Fault-Mode")
        r_retry = await client.post("/tickets", json=payload, headers=headers)
        assert r_retry.status_code == 200
        created_id = r_retry.json()["ticket_id"]

        r_third = await client.post("/tickets", json=payload, headers=headers)
        assert r_third.status_code == 200
        assert r_third.json()["ticket_id"] == created_id


@pytest.mark.asyncio
async def test_reindex_removes_old_version():
    ns = f"test_reindex_ns_{RUN_ID}"
    doc_v1 = {
        "document_id": "quota_policy",
        "version": 1,
        "title": "Лимит",
        "text": "Старый лимит 100 МиБ",
        "scope": "public",
        "status": "current",
    }
    doc_v2 = {
        "document_id": "quota_policy",
        "version": 2,
        "title": "Лимит",
        "text": "Новый лимит 500 МиБ",
        "scope": "public",
        "status": "current",
    }
    async with AsyncSessionLocal() as db:
        # индексация 1-ой версии документа
        await index_documents(db, [doc_v1], namespace=ns)
        # обновление до 2-ой версии и повторная индексация (дублей не должно быть)
        await index_documents(db, [doc_v2], namespace=ns)
        await index_documents(db, [doc_v2], namespace=ns)

        res, _ = await search_knowledge(
            db=db,
            query="Лимит МиБ",
            namespace=ns,
            top_k=5,
            candidate_pool_k=5,
            similarity_threshold=-1.0,
            lexical_weight=0.0,
            index_version="idx-v1.0",
        )
        versions = [d.version for d in res.documents if d.document_id == "quota_policy"]
        # осталась одна запись 2-ой версии
        assert versions == [2]


@pytest.mark.asyncio
async def test_memory_lifecycle_and_user_isolation():
    async with AsyncSessionLocal() as db:
        # создание и чтение факта пользователя alice
        await remember_fact(
            db, user_id="alice", memory_key="client_os", value="Windows"
        )
        mem_v1 = await retrieve_relevant_memory(db, user_id="alice", query="ОС Windows")
        assert len(mem_v1) == 1 and mem_v1[0]["value"] == "Windows"

        # обновление факта пользователя alice
        await remember_fact(db, user_id="alice", memory_key="client_os", value="Linux")
        mem_v2 = await retrieve_relevant_memory(db, user_id="alice", query="ОС Linux")
        assert len(mem_v2) == 1 and mem_v2[0]["value"] == "Linux"

        # изоляция: boris не должен получать факты alice при векторном поиске
        boris_mem = await retrieve_relevant_memory(
            db, user_id="boris", query="client_os Linux"
        )
        assert boris_mem == []

        # удалённый факт не возвращается при поиске
        assert await delete_fact(db, user_id="alice", memory_key="client_os") is True
        alice_mem = await retrieve_relevant_memory(
            db, user_id="alice", query="client_os Linux"
        )
        assert alice_mem == []


@pytest.mark.asyncio
async def test_tool_validation_and_citation_sanitization():
    alice = Identity(user_id="alice", tenant_id="aurora")
    cfg = get_cfg()
    async with AsyncSessionLocal() as db:
        # неизвестный инструмент блокируется до выполнения
        _, meta_unk = await execute_tool(
            "drop_db", "{}", alice, "Bearer x", "s1", "default", cfg, db
        )
        assert meta_unk["status"] == "unknown_tool"

        # попытка передать лишнее поле в аргументы (tenant_id в get_service_status)
        # отклоняется Pydantic-валидацией (extra="forbid")
        _, meta_val = await execute_tool(
            "get_service_status",
            '{"service_id":"upload","tenant_id":"borealis"}',
            alice,
            "Bearer x",
            "s1",
            "default",
            cfg,
            db,
        )
        assert meta_val["status"] == "validation_error"

    # удаление ссылок на документы, не переданные в контекст
    cleaned = _sanitize_citations(
        "Правило из [upload_limits v2] и закрытого [secret_note v1].",
        {"[upload_limits v2]"},
    )
    assert "[upload_limits v2]" in cleaned
    assert "[secret_note v1]" not in cleaned


@pytest.mark.asyncio
async def test_chat_concurrency_conflict_and_proposal_confirm_flow():
    async def _fake_stream(*args, **kwargs):
        async def _gen():
            yield SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="Ответ с имитатором", tool_calls=None
                        )
                    )
                ],
            )
            yield SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5), choices=[]
            )

        await asyncio.sleep(0.15)
        return _gen()

    real_httpx_client = httpx.AsyncClient

    def _in_memory_domain(*args, **kwargs):
        kwargs["transport"] = ASGITransport(app=domain_app)
        return real_httpx_client(*args, **kwargs)

    with (
        patch("nimbus.agent.engine.AsyncOpenAI") as mock_openai,
        patch(
            "nimbus.agent.retrieval.httpx.AsyncClient", side_effect=_in_memory_domain
        ),
    ):
        mock_openai.return_value.chat.completions.create.side_effect = _fake_stream

        async with AsyncClient(
            transport=ASGITransport(app=agent_app), base_url="http://test"
        ) as client:
            headers = {"Authorization": f"Bearer {env_settings.token_alice}"}

            # два одновременных запроса в один диалог: первый захватывает блокировку (200), второй получает 409
            async def _send(idem: str):
                return await client.post(
                    "/chat/stream",
                    json={"session_id": f"race-sess-{RUN_ID}", "text": "Привет"},
                    headers={**headers, "Idempotency-Key": idem},
                )

            r1, r2 = await asyncio.gather(
                _send(f"race-1-{RUN_ID}"), _send(f"race-2-{RUN_ID}")
            )
            codes = sorted([r1.status_code, r2.status_code])
            assert codes == [200, 409]

            # повторное использование Idempotency-Key с другим текстом сообщения блокируется со статусом 409
            winner_key = (
                f"race-1-{RUN_ID}" if r1.status_code == 200 else f"race-2-{RUN_ID}"
            )
            r_diff = await client.post(
                "/chat/stream",
                json={"session_id": f"race-sess-{RUN_ID}", "text": "Другой вопрос"},
                headers={**headers, "Idempotency-Key": winner_key},
            )
            assert r_diff.status_code == 409

            # создание и подтверждение черновика
            alice = Identity(user_id="alice", tenant_id="aurora")
            async with AsyncSessionLocal() as db:
                prop = await create_proposal(
                    db=db,
                    identity=alice,
                    session_id=f"confirm-sess-{RUN_ID}",
                    service_id=ServiceId.UPLOAD,
                    subject="Медленная загрузка",
                    description="Тестовое обращение",
                    priority=TicketPriority.P3,
                )

            r_conf = await client.post(
                f"/proposals/{prop.proposal_id}/confirm",
                json={"idempotency_key": f"conf-key-{RUN_ID}"},
                headers=headers,
            )
            assert r_conf.status_code == 200
            assert r_conf.json()["status"] == "confirmed"
            assert r_conf.json()["ticket_id"].startswith("T-")

            # повторная загрузка данных (seed_namespace) сохраняет созданные обращения
            created_ticket_id = r_conf.json()["ticket_id"]
            async with AsyncSessionLocal() as db:
                await seed_namespace(
                    db, namespace="default")
                tkt_res, tkt_meta = await execute_tool(
                    "get_ticket",
                    f'{{"ticket_id": "{created_ticket_id}"}}',
                    alice,
                    f"Bearer {env_settings.token_alice}",
                    f"confirm-sess-{RUN_ID}",
                    "default",
                    get_cfg(),
                    db,
                )
            assert tkt_meta["status"] == "ok"
            assert tkt_res["ticket_id"] == created_ticket_id
