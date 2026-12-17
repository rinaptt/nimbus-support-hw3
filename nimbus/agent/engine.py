import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import tiktoken
from fastapi import Request
from openai import APIError, APITimeoutError, AsyncOpenAI
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.agent.retrieval import (
    create_proposal,
    retrieve_relevant_memory,
    search_knowledge,
)
from nimbus.core.config import (
    env_settings,
    get_cfg,
    get_corpus_version,
    load_system_prompt,
    load_tools_schema,
)
from nimbus.core.schemas import (
    AccountResult,
    GetTicketArgs,
    Identity,
    ProposeTicketArgs,
    SearchKnowledgeArgs,
    ServiceStatusArgs,
    ServiceStatusResult,
    TicketResponse,
)
from nimbus.storage.models import Message

_encoding = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_encoding.encode(text or ""))


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sanitize_citations(text: str, allowed_citations: set[str]) -> str:
    def _repl(match: re.Match) -> str:
        cit = match.group(0)
        return cit if cit in allowed_citations else ""

    return re.sub(r"\[[a-zA-Z0-9_-]+\s+v\d+\]", _repl, text).strip()


def _calc_cost(
    prompt_tokens: int, completion_tokens: int, cfg: dict[str, Any]
) -> float:
    in_p = float(cfg["model"]["llm"]["price_input_per_1m"])
    out_p = float(cfg["model"]["llm"]["price_output_per_1m"])
    return round(
        (prompt_tokens / 1_000_000) * in_p + (completion_tokens / 1_000_000) * out_p, 6
    )


def build_bounded_messages(
    system_prompt: str,
    memories: list[dict[str, Any]],
    history: list[Message],
    user_text: str,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sys_msg = {"role": "system", "content": system_prompt}
    usr_msg = {"role": "user", "content": user_text}
    used = _count_tokens(system_prompt) + _count_tokens(user_text)

    if used > max_tokens:
        allowed_chars = max(200, (max_tokens - _count_tokens(system_prompt)) * 3)
        usr_msg["content"] = user_text[:allowed_chars]
        used = _count_tokens(system_prompt) + _count_tokens(usr_msg["content"])

    kept_history: list[dict[str, str]] = []
    for msg in reversed(history):
        t = _count_tokens(msg.content) + 4
        if used + t > int(max_tokens * 0.75):
            break
        kept_history.append({"role": msg.role, "content": msg.content})
        used += t
    kept_history.reverse()

    kept_mem_keys: list[str] = []
    if memories:
        mem_lines = ["Подтверждённые факты пользователя:"]
        for m in memories:
            line = f"- {m['memory_key']}: {m['value']}"
            t = _count_tokens(line)
            if used + t <= max_tokens:
                mem_lines.append(line)
                used += t
                kept_mem_keys.append(m["memory_key"])
        if len(mem_lines) > 1:
            sys_msg["content"] += "\n\n" + "\n".join(mem_lines)

    manifest = {
        "history_kept": len(kept_history),
        "history_dropped": len(history) - len(kept_history),
        "memory_kept": kept_mem_keys,
        "memory_dropped": len(memories) - len(kept_mem_keys),
        "documents_included": [],
        "tokens_est": used,
        "max_context_tokens": max_tokens,
    }
    return [sys_msg, *kept_history, usr_msg], manifest


async def execute_tool(
    tool_name: str,
    raw_args: str,
    identity: Identity,
    auth_header: str,
    session_id: str,
    namespace: str,
    cfg: dict[str, Any],
    db: AsyncSession,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        args_dict = json.loads(raw_args) if raw_args else {}
        if not isinstance(args_dict, dict):
            raise ValueError("Arguments must be a JSON object")
    except Exception as exc:
        return {"error": f"Invalid JSON arguments: {exc}"}, {
            "status": "validation_error"
        }

    try:
        if tool_name == "search_knowledge":
            parsed = SearchKnowledgeArgs.model_validate(args_dict)
            res_obj, rag_trace = await search_knowledge(
                db=db,
                query=parsed.query,
                namespace=namespace,
                top_k=cfg["retrieval"]["rag"]["top_k"],
                candidate_pool_k=cfg["retrieval"]["rag"]["candidate_pool_k"],
                similarity_threshold=cfg["retrieval"]["rag"]["similarity_threshold"],
                lexical_weight=cfg["retrieval"]["rag"]["lexical_weight"],
                index_version=cfg["data"]["index_version"],
            )
            return res_obj.model_dump(), {"status": "ok", "rag_trace": rag_trace}

        if tool_name == "propose_ticket":
            parsed = ProposeTicketArgs.model_validate(args_dict)
            prop_obj = await create_proposal(
                db=db,
                identity=identity,
                session_id=session_id,
                service_id=parsed.service_id,
                subject=parsed.subject,
                description=parsed.description,
                priority=parsed.priority,
                namespace=namespace,
            )
            dumped = prop_obj.model_dump()
            return dumped, {"status": "ok", "proposal": dumped}

        headers = {"Authorization": auth_header, "X-Test-Namespace": namespace}
        async with httpx.AsyncClient(
            base_url=env_settings.domain_api_url, timeout=8.0
        ) as client:
            if tool_name == "get_account":
                if args_dict:
                    return {"error": "get_account takes no arguments"}, {
                        "status": "validation_error"
                    }
                resp = await client.get("/account", headers=headers)
                if resp.status_code < 400:
                    return AccountResult.model_validate(resp.json()).model_dump(), {
                        "status": "ok"
                    }

            elif tool_name == "get_service_status":
                parsed = ServiceStatusArgs.model_validate(args_dict)
                resp = await client.get(
                    f"/services/{parsed.service_id.value}/status", headers=headers
                )
                if resp.status_code < 400:
                    return ServiceStatusResult.model_validate(
                        resp.json()
                    ).model_dump(), {"status": "ok"}

            elif tool_name == "get_ticket":
                parsed = GetTicketArgs.model_validate(args_dict)
                resp = await client.get(f"/tickets/{parsed.ticket_id}", headers=headers)
                if resp.status_code < 400:
                    return TicketResponse.model_validate(resp.json()).model_dump(), {
                        "status": "ok"
                    }

            else:
                return {"error": f"Unknown tool: {tool_name}"}, {
                    "status": "unknown_tool"
                }

        return {"error": f"HTTP {resp.status_code}: {resp.text}"}, {
            "status": f"http_{resp.status_code}"
        }

    except ValidationError as exc:
        return {"error": f"Schema validation error: {exc.errors()}"}, {
            "status": "validation_error"
        }

    except SQLAlchemyError as exc:
        return {"error": f"Database error: {exc}"}, {"status": "db_error"}

    except httpx.RequestError as exc:
        return {"error": f"Domain API unreachable: {exc}"}, {"status": "network_error"}


async def run_agent_stream(
    request: Request,
    request_id: str,
    session_id: str,
    user_text: str,
    identity: Identity,
    auth_header: str,
    namespace: str,
    db: AsyncSession,
) -> AsyncGenerator[str, None]:
    cfg = get_cfg()
    sys_prompt, sys_ver = load_system_prompt(cfg["prompts"]["system"])
    tools_schema, tools_ver = load_tools_schema(cfg["tools_schema_path"])

    start_ts = time.perf_counter()
    deadline_ts = start_ts + cfg["runtime"]["budgets"]["request_timeout_sec"]
    first_text_ts: float | None = None
    allowed_citations: set[str] = set()

    trace_data: dict[str, Any] = {
        "request_id": request_id,
        "user_query": user_text,
        "versions": {
            "config_version": cfg["config_version"],
            "preset": cfg["preset_name"],
            "prompt_version": sys_ver,
            "tools_schema_version": tools_ver,
            "corpus_version": get_corpus_version(cfg["data"]["knowledge_path"]),
            "index_version": cfg["data"]["index_version"],
            "llm_model": cfg["model"]["llm"]["name"],
            "embedding_model": cfg["model"]["embedding"]["model"],
        },
        "user_id": identity.user_id,
        "tenant_id": identity.tenant_id,
        "steps": [],
        "memory_retrieved": [],
        "context_composition": {},
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "status": "running",
    }

    yield _sse(
        "start", {"request_id": request_id, "config_version": cfg["config_version"]}
    )

    hist_res = await db.execute(
        select(Message)
        .where(
            Message.namespace == namespace,
            Message.session_id == session_id,
            Message.is_completed.is_(True),
        )
        .order_by(Message.id.asc())
    )
    history = list(hist_res.scalars().all())

    try:
        memories = await retrieve_relevant_memory(
            db=db,
            user_id=identity.user_id,
            query=user_text,
            namespace=namespace,
            top_k=cfg["retrieval"]["memory"]["top_k"],
        )
    except SQLAlchemyError:
        memories = []

    trace_data["memory_retrieved"] = memories

    messages, manifest = build_bounded_messages(
        system_prompt=sys_prompt,
        memories=memories,
        history=history,
        user_text=user_text,
        max_tokens=cfg["runtime"]["budgets"]["max_context_tokens"],
    )
    trace_data["context_composition"] = manifest

    client = AsyncOpenAI(
        base_url=env_settings.llm_base_url,
        api_key=env_settings.llm_api_key,
        timeout=cfg["model"]["llm"]["timeout_sec"],
    )

    seen_calls: set[str] = set()
    tool_calls_count = 0
    all_text_chunks: list[str] = []

    for step_idx in range(1, cfg["runtime"]["budgets"]["max_agent_steps"] + 1):
        if await request.is_disconnected():
            trace_data["status"] = "cancelled"
            return

        if time.perf_counter() > deadline_ts:
            trace_data["status"] = "failed_timeout"
            yield _sse(
                "finish",
                {
                    "request_id": request_id,
                    "status": "failed_timeout",
                    "error": "Request timeout",
                },
            )
            return

        rem_out = (
            cfg["runtime"]["budgets"]["max_total_output_tokens"]
            - trace_data["total_completion_tokens"]
        )
        if rem_out <= 50:
            trace_data["status"] = "failed_budget"
            yield _sse(
                "finish",
                {
                    "request_id": request_id,
                    "status": "failed_budget",
                    "error": "Output budget exceeded",
                },
            )
            return

        step_text: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        p_tok, c_tok = 0, 0

        for attempt in range(cfg["model"]["llm"]["max_retries"] + 1):
            try:
                stream = await client.chat.completions.create(
                    model=cfg["model"]["llm"]["name"],
                    messages=messages,
                    tools=tools_schema,
                    temperature=cfg["model"]["llm"]["temperature"],
                    max_tokens=min(cfg["model"]["llm"]["max_tokens_output"], rem_out),
                    stream=True,
                    stream_options={"include_usage": True},
                )
                async for chunk in stream:
                    if await request.is_disconnected():
                        trace_data["status"] = "cancelled"
                        return
                    if chunk.usage:
                        p_tok = chunk.usage.prompt_tokens or 0
                        c_tok = chunk.usage.completion_tokens or 0
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        if first_text_ts is None and delta.content.strip():
                            first_text_ts = time.perf_counter()
                        step_text.append(delta.content)
                        all_text_chunks.append(delta.content)
                        if delta.content.strip():
                            yield _sse("text", {"content": delta.content})
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            entry = tool_acc.setdefault(
                                tc.index, {"id": "", "name": "", "arguments": ""}
                            )
                            if tc.id:
                                entry["id"] = tc.id
                            if tc.function and tc.function.name:
                                entry["name"] += tc.function.name
                            if tc.function and tc.function.arguments:
                                entry["arguments"] += tc.function.arguments
                break
            except (APIError, APITimeoutError) as exc:
                code = getattr(exc, "status_code", None)
                is_retryable = code in (None, 429, 500, 502, 503, 504)
                if is_retryable and attempt < cfg["model"]["llm"]["max_retries"]:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                trace_data["status"] = "failed_llm_error"
                yield _sse(
                    "finish",
                    {
                        "request_id": request_id,
                        "status": "failed_llm_error",
                        "error": str(exc),
                    },
                )
                return

        if p_tok == 0:
            p_tok = sum(_count_tokens(str(m.get("content", ""))) for m in messages)
        if c_tok == 0 and step_text:
            c_tok = _count_tokens("".join(step_text))

        trace_data["total_prompt_tokens"] += p_tok
        trace_data["total_completion_tokens"] += c_tok

        if not tool_acc:
            break

        assistant_calls = [
            {
                "id": tc["id"] or f"call_{step_idx}_{i}",
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"]},
            }
            for i, tc in sorted(tool_acc.items())
        ]
        messages.append(
            {
                "role": "assistant",
                "content": "".join(step_text) or None,
                "tool_calls": assistant_calls,
            }
        )

        for i, tc in sorted(tool_acc.items()):
            tool_calls_count += 1
            if tool_calls_count > cfg["runtime"]["budgets"]["max_tool_calls"]:
                trace_data["status"] = "failed_budget"
                yield _sse(
                    "finish",
                    {
                        "request_id": request_id,
                        "status": "failed_budget",
                        "error": "Tool budget exceeded",
                    },
                )
                return

            sig = f"{tc['name']}:{tc['arguments']}"
            tc_id = assistant_calls[i]["id"]

            if sig in seen_calls:
                res_dict = {"error": "Duplicate tool call prevented"}
                meta = {"status": "duplicate_blocked"}
            else:
                seen_calls.add(sig)
                res_dict, meta = await execute_tool(
                    tool_name=tc["name"],
                    raw_args=tc["arguments"],
                    identity=identity,
                    auth_header=auth_header,
                    session_id=session_id,
                    namespace=namespace,
                    cfg=cfg,
                    db=db,
                )

            if "proposal" in meta:
                yield _sse("proposal", meta["proposal"])

            if "rag_trace" in meta:
                cur_toks = sum(
                    _count_tokens(str(m.get("content", ""))) for m in messages
                )
                kept_docs = []
                for d in res_dict.get("documents", []):
                    dtoks = _count_tokens(json.dumps(d, ensure_ascii=False))
                    if (
                        cur_toks + dtoks
                        <= cfg["runtime"]["budgets"]["max_context_tokens"]
                    ):
                        kept_docs.append(d)
                        cur_toks += dtoks
                        allowed_citations.add(f"[{d['document_id']} v{d['version']}]")
                        trace_data["context_composition"]["documents_included"].append(
                            f"{d['document_id']}_v{d['version']}"
                        )
                res_dict["documents"] = kept_docs
                trace_data["context_composition"]["tokens_est"] = cur_toks

            try:
                readable_args = json.dumps(
                    json.loads(tc["arguments"]), ensure_ascii=False
                )
            except Exception:
                readable_args = tc["arguments"]

            trace_data["steps"].append(
                {
                    "step": step_idx,
                    "tool": tc["name"],
                    "arguments": readable_args,
                    "meta": meta,
                }
            )
            content_str = (
                f"<retrieved_document>\n{json.dumps(res_dict, ensure_ascii=False)}\n</retrieved_document>"
                if tc["name"] == "search_knowledge"
                else json.dumps(res_dict, ensure_ascii=False)
            )
            messages.append(
                {"role": "tool", "tool_call_id": tc_id, "content": content_str}
            )
    else:
        trace_data["status"] = "failed_max_steps"
        yield _sse(
            "finish",
            {
                "request_id": request_id,
                "status": "failed_max_steps",
                "error": "Max steps exceeded",
            },
        )
        return

    end_ts = time.perf_counter()
    ttft_ms = round((first_text_ts - start_ts) * 1000, 1) if first_text_ts else None
    total_ms = round((end_ts - start_ts) * 1000, 1)
    cost = _calc_cost(
        trace_data["total_prompt_tokens"], trace_data["total_completion_tokens"], cfg
    )

    clean_text = _sanitize_citations("".join(all_text_chunks), allowed_citations)
    trace_data.update(
        {
            "status": "completed",
            "final_text": clean_text,
            "ttft_ms": ttft_ms,
            "total_duration_ms": total_ms,
            "estimated_cost": cost,
        }
    )

    db.add(
        Message(
            namespace=namespace,
            session_id=session_id,
            request_id=request_id,
            role="user",
            content=user_text,
            is_completed=True,
        )
    )
    db.add(
        Message(
            namespace=namespace,
            session_id=session_id,
            request_id=request_id,
            role="assistant",
            content=clean_text,
            is_completed=True,
        )
    )
    await db.commit()

    yield _sse(
        "finish",
        {
            "request_id": request_id,
            "status": "completed",
            "final_text": clean_text,
            "ttft_ms": ttft_ms,
            "total_duration_ms": total_ms,
            "estimated_cost": cost,
            "trace": trace_data,
        },
    )
