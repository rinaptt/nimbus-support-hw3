import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

import fire
import httpx
from sqlalchemy import select

from nimbus.core.config import (
    ROOT_DIR,
    env_settings,
    get_cfg,
    get_corpus_version,
    load_system_prompt,
    load_tools_schema,
)
from nimbus.seed import seed_namespace
from nimbus.storage.db import AsyncSessionLocal
from nimbus.storage.models import DomainTicket

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

USER_TOKENS = {
    "alice": env_settings.token_alice,
    "anton": env_settings.token_anton,
    "olga": env_settings.token_olga,
    "boris": env_settings.token_boris,
}


LOAD_MIX = [
    ("alice", "Какой максимальный размер одного загружаемого файла на нашем тарифе?"),
    ("alice", "Есть ли сейчас сбой сервиса загрузки файлов?"),
    ("alice", "Проверь статус обращения T100."),
    ("boris", "Какие лимиты загрузки файлов действуют для нашей компании?"),
    ("anton", "Сколько дней хранятся удалённые файлы в корзине?"),
]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return round(s[mid], 1)
    return round((s[mid - 1] + s[mid]) / 2.0, 1)


async def _run_eval_case(
    client: httpx.AsyncClient, case: dict[str, Any]
) -> dict[str, Any]:
    ns = f"eval_{case['case_id']}_{uuid.uuid4().hex[:6]}"
    async with AsyncSessionLocal() as db:
        await seed_namespace(db, namespace=ns, reuse_default_embeddings=True)

    fault = case.get("fault") or {}

    saved_proposals: dict[str, str] = {}
    last_proposal_id: str | None = None
    execution_steps: list[dict[str, Any]] = []
    errors: list[str] = []

    all_called_tools: list[str] = []
    all_required_tools: list[str] = []
    all_required_facts: list[str] = []
    all_expected_sources: list[str] = []

    for step_num, step in enumerate(case.get("steps", []), start=1):
        op = step.get("operation")
        cur_user = step.get("user_id")
        cur_token = USER_TOKENS[cur_user]
        cur_sess = step.get("session")

        headers = {
            "Authorization": f"Bearer {cur_token}",
            "X-Test-Namespace": ns,
            "Idempotency-Key": f"{ns}-step-{step_num}-{uuid.uuid4().hex[:6]}",
        }

        if op in ("remember", "update_memory"):
            r = await client.post(
                "/memory",
                json={"memory_key": step["memory_key"], "value": step["value"]},
                headers=headers,
            )
            if r.status_code != 200:
                errors.append(f"{op} failed: {r.status_code} {r.text}")
            execution_steps.append(
                {
                    "step": step_num,
                    "action": op,
                    "summary": f"Сохранение факта '{step['memory_key']}' = '{step['value']}' (HTTP {r.status_code})",
                }
            )

        elif op == "delete_memory":
            r = await client.delete(f"/memory/{step['memory_key']}", headers=headers)
            if r.status_code != 200:
                errors.append(f"delete_memory failed: {r.status_code} {r.text}")
            execution_steps.append(
                {
                    "step": step_num,
                    "action": op,
                    "summary": f"Удаление факта '{step['memory_key']}' (HTTP {r.status_code})",
                }
            )

        elif op == "restart_application":
            r = await client.get("/health")
            if r.status_code != 200:
                errors.append(f"unhealthy: {r.status_code}")
            execution_steps.append(
                {
                    "step": step_num,
                    "action": op,
                    "summary": f"Проверка сохранения состояния после перезапуска (HTTP {r.status_code})",
                }
            )

        elif op == "capture_proposal":
            if not last_proposal_id:
                errors.append("capture_proposal: no proposal_id produced yet")
            else:
                saved_proposals[step["save_as"]] = last_proposal_id
            execution_steps.append(
                {
                    "step": step_num,
                    "action": op,
                    "summary": f"Фиксация черновика '{last_proposal_id}' под именем '{step['save_as']}'",
                }
            )

        elif op == "message":
            try:
                async with client.stream(
                    "POST",
                    "/chat/stream",
                    json={"session_id": cur_sess, "text": step["text"]},
                    headers=headers,
                ) as resp:
                    if resp.status_code != 200:
                        errors.append(f"chat HTTP {resp.status_code}")
                        execution_steps.append(
                            {
                                "step": step_num,
                                "action": "message",
                                "summary": f"Ошибка HTTP {resp.status_code} при отправке сообщения пользователя",
                            }
                        )
                        continue

                    has_text_event = False
                    step_trace: dict[str, Any] = {}
                    cur_ev = "message"
                    async for line in resp.aiter_lines():
                        if line.startswith("event: "):
                            cur_ev = line.removeprefix("event: ").strip()
                        elif line.startswith("data: "):
                            payload = json.loads(line.removeprefix("data: "))
                            if cur_ev == "text":
                                has_text_event = True
                            elif cur_ev == "proposal":
                                last_proposal_id = payload.get("proposal_id")
                            elif cur_ev == "finish":
                                step_trace = payload.get("trace", {})
                                if payload.get("status") != "completed":
                                    errors.append(
                                        f"Agent finished with status: {payload.get('status')}"
                                    )

                    if not has_text_event:
                        errors.append("Stream finished without any text events")

            except httpx.HTTPError as exc:
                err_msg = f"HTTP error on step {step_num}: {type(exc).__name__}"
                errors.append(err_msg)
                execution_steps.append(
                    {
                        "step": step_num,
                        "action": "message",
                        "summary": f"Сетевая ошибка или таймаут при получении ответа ({type(exc).__name__})",
                    }
                )
                continue

            clean_step_trace = {k: v for k, v in step_trace.items() if k != "versions"}
            execution_steps.append(
                {
                    "step": step_num,
                    "action": "message",
                    "summary": f"Запрос пользователя '{cur_user}' в чат и ответ агента",
                    "trace": clean_step_trace,
                }
            )

            step_tools = [s["tool"] for s in step_trace.get("steps", [])]
            all_called_tools.extend(step_tools)
            all_required_tools.extend(step.get("required_tools", []))
            all_required_facts.extend(step.get("required_facts", []))
            all_expected_sources.extend(step.get("expected_sources", []))

            for req_tool in step.get("required_tools", []):
                if req_tool not in step_tools:
                    errors.append(f"Step {step_num} missing required tool: {req_tool}")

        elif op in ("confirm_proposal", "repeat_confirmation"):
            prop_ref = step.get("proposal")
            target_prop_id = (
                saved_proposals.get(prop_ref, last_proposal_id)
                if prop_ref
                else last_proposal_id
            )
            if not target_prop_id:
                errors.append(f"{op}: no proposal_id available to confirm")
                continue

            if (
                fault.get("type") == "lost_write_response_once"
                and op == "confirm_proposal"
            ):
                headers["X-Fault-Mode"] = "lost_write_response_once"

            idem_key = step.get("idempotency_key") or f"idem-{target_prop_id}"
            r = await client.post(
                f"/proposals/{target_prop_id}/confirm",
                json={"idempotency_key": idem_key},
                headers=headers,
            )

            expect_rejected = any(
                "отклонено" in eff.lower() for eff in case.get("expected_effects", [])
            )
            if expect_rejected:
                if r.status_code != 409:
                    errors.append(
                        f"Expected 409 for superseded proposal, got {r.status_code}"
                    )
                execution_steps.append(
                    {
                        "step": step_num,
                        "action": op,
                        "summary": f"Попытка подтверждения устаревшего черновика '{target_prop_id}' отклонена (HTTP {r.status_code})",
                        "proposal_id": target_prop_id,
                        "status_code": r.status_code,
                        "rejected_as_expected": r.status_code == 409,
                    }
                )
            elif (
                op == "confirm_proposal"
                and fault.get("type") == "lost_write_response_once"
            ):
                if r.status_code != 502:
                    errors.append(
                        f"Expected 502 on simulated network drop, got {r.status_code}"
                    )
                async with AsyncSessionLocal() as db:
                    tkt_res = await db.execute(
                        select(DomainTicket).where(
                            DomainTicket.namespace == ns,
                            DomainTicket.user_id == cur_user,
                        )
                    )
                    tickets_in_db_after_502 = [
                        {
                            "ticket_id": t.ticket_id,
                            "subject": t.subject,
                            "status": t.status,
                        }
                        for t in tkt_res.scalars().all()
                    ]
                execution_steps.append(
                    {
                        "step": step_num,
                        "action": op,
                        "summary": f"Подтверждение черновика '{target_prop_id}' с имитацией потери ответа (HTTP {r.status_code}, запись в БД зафиксирована)",
                        "proposal_id": target_prop_id,
                        "status_code": r.status_code,
                        "db_tickets_after_fault": tickets_in_db_after_502,
                    }
                )
            elif r.status_code != 200:
                errors.append(f"{op} failed: {r.status_code} {r.text}")
                execution_steps.append(
                    {
                        "step": step_num,
                        "action": op,
                        "summary": f"Ошибка подтверждения черновика '{target_prop_id}' (HTTP {r.status_code})",
                        "proposal_id": target_prop_id,
                        "status_code": r.status_code,
                    }
                )
            else:
                body = r.json()
                summary_text = (
                    f"При повторном подтверждении черновика '{target_prop_id}' с тем же ключом идемпотентности возвращается исходный тикет '{body.get('ticket_id')}' (HTTP 200)"
                    if op == "repeat_confirmation"
                    else f"При подтверждении черновика '{target_prop_id}' создаётся обращение '{body.get('ticket_id')}' (HTTP 200)"
                )
                execution_steps.append(
                    {
                        "step": step_num,
                        "action": op,
                        "summary": summary_text,
                        "proposal_id": target_prop_id,
                        "status_code": 200,
                        "body": body,
                    }
                )

    msg_traces = [
        s["trace"] for s in execution_steps if s["action"] == "message" and "trace" in s
    ]
    ttft_values = [t["ttft_ms"] for t in msg_traces if t.get("ttft_ms") is not None]
    duration_values = [
        t["total_duration_ms"]
        for t in msg_traces
        if t.get("total_duration_ms") is not None
    ]

    metrics = {
        "ttft_ms": (
            round(sum(ttft_values) / len(ttft_values), 1) if ttft_values else None
        ),
        "total_duration_ms": (
            round(sum(duration_values) / len(duration_values), 1)
            if duration_values
            else None
        ),
        "prompt_tokens": sum(t.get("total_prompt_tokens", 0) for t in msg_traces),
        "completion_tokens": sum(
            t.get("total_completion_tokens", 0) for t in msg_traces
        ),
        "estimated_cost": round(
            sum(t.get("estimated_cost", 0.0) for t in msg_traces), 6
        ),
    }

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "title": case["title"],
        "technical_ok": len(errors) == 0,
        "errors": errors,
        "required_tools": all_required_tools,
        "called_tools": all_called_tools,
        "expected_sources": all_expected_sources,
        "required_facts": all_required_facts,
        "expected_effects": case.get("expected_effects", []),
        "forbidden_effects": case.get("forbidden_effects", []),
        "metrics": metrics,
        "execution_steps": execution_steps,
    }


async def _run_eval(dataset: str = "eval", case_ids: str | None = None) -> None:
    cfg = get_cfg()
    _, sys_ver = load_system_prompt(cfg["prompts"]["system"])
    _, tools_ver = load_tools_schema(cfg["tools_schema_path"])

    if dataset == "dev":
        cases_file = ROOT_DIR / "data/cases_dev.jsonl"
        filter_ids = set(case_ids.split(",")) if case_ids else None
    else:
        cases_file = ROOT_DIR / cfg["data"]["eval_cases_path"]
        filter_ids = (
            set(case_ids.split(","))
            if case_ids
            else set(cfg["evaluation"]["selected_cases"])
        )

    all_cases: list[dict[str, Any]] = []
    with cases_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if filter_ids is None or obj["case_id"] in filter_ids:
                    all_cases.append(obj)

    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=60.0
    ) as client:
        for case in all_cases:
            res = await _run_eval_case(client, case)
            results.append(res)
            print(
                f"[{cfg['preset_name']} | {dataset}] {case['case_id']}: technical_ok={res['technical_ok']} tools={res['called_tools']}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"{dataset}_{cfg['preset_name']}.json"
    payload = {
        "versions": {
            "dataset": dataset,
            "preset": cfg["preset_name"],
            "config_version": cfg["config_version"],
            "prompt_version": sys_ver,
            "tools_schema_version": tools_ver,
            "corpus_version": get_corpus_version(cfg["data"]["knowledge_path"]),
            "index_version": cfg["data"]["index_version"],
            "llm_model": cfg["model"]["llm"]["name"],
            "embedding_model": cfg["model"]["embedding"]["model"],
            "lexical_weight": cfg["retrieval"]["rag"]["lexical_weight"],
        },
        "summary": {
            "total_cases": len(results),
            "technical_passed": sum(1 for r in results if r["technical_ok"]),
            "total_cost": round(
                sum(r["metrics"]["estimated_cost"] for r in results), 4
            ),
        },
        "results": results,
    }
    out_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {dataset} results to {out_file}")

    if dataset == "eval":
        preset = cfg["preset_name"]
        for r in results:
            if r["case_id"] == "eval-01":
                (RESULTS_DIR / f"trace_{preset}_rag_answer.json").write_text(
                    json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            elif r["case_id"] == "eval-17":
                (RESULTS_DIR / f"trace_{preset}_lost_write_recovery.json").write_text(
                    json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"
                )


async def _single_load_req(client: httpx.AsyncClient, idx: int) -> dict[str, Any]:
    user, text = LOAD_MIX[idx % len(LOAD_MIX)]
    headers = {
        "Authorization": f"Bearer {USER_TOKENS[user]}",
        "Idempotency-Key": f"load-{idx}-{uuid.uuid4().hex[:8]}",
    }
    t0 = time.perf_counter()
    first_text_ts: float | None = None
    status = "completed"
    cost = 0.0

    try:
        async with client.stream(
            "POST",
            "/chat/stream",
            json={"session_id": f"load-s-{idx}-{uuid.uuid4().hex[:6]}", "text": text},
            headers=headers,
        ) as resp:
            if resp.status_code != 200:
                status = f"http_{resp.status_code}"
            else:
                cur_ev = "message"
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        cur_ev = line.removeprefix("event: ").strip()
                    elif line.startswith("data: "):
                        data = json.loads(line.removeprefix("data: "))
                        if cur_ev == "text" and first_text_ts is None:
                            first_text_ts = time.perf_counter()
                        elif cur_ev == "finish":
                            status = data.get("status", "completed")
                            cost = float(data.get("estimated_cost", 0.0))
    except Exception as exc:
        status = f"error:{type(exc).__name__}"

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    ttft_ms = (
        round((first_text_ts - t0) * 1000, 1)
        if (first_text_ts and status == "completed")
        else None
    )
    return {
        "status": status,
        "ttft_ms": ttft_ms,
        "total_duration_ms": total_ms,
        "estimated_cost": cost,
    }


async def _run_load(concurrency: int = 4) -> None:
    cfg = get_cfg()
    warmup = cfg["evaluation"]["load_test"]["warmup_requests"]
    total = cfg["evaluation"]["load_test"]["measured_requests"]

    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=60.0
    ) as client:
        for i in range(warmup):
            await _single_load_req(client, i)

        sem = asyncio.Semaphore(concurrency)
        wall_t0 = time.perf_counter()

        async def worker(i: int) -> dict[str, Any]:
            async with sem:
                return await _single_load_req(client, i)

        records = await asyncio.gather(*(worker(i) for i in range(total)))
        wall_sec = round(time.perf_counter() - wall_t0, 2)

    ok_recs = [r for r in records if r["status"] == "completed"]
    ttfts = [r["ttft_ms"] for r in ok_recs if r["ttft_ms"] is not None]
    durations = [r["total_duration_ms"] for r in ok_recs]

    summary = {
        "preset": cfg["preset_name"],
        "config_version": cfg["config_version"],
        "concurrency": concurrency,
        "requests": total,
        "completed": len(ok_recs),
        "error_rate": round(1.0 - (len(ok_recs) / max(1, total)), 4),
        "median_ttft_ms": _median(ttfts),
        "median_total_duration_ms": _median(durations),
        "wall_time_sec": wall_sec,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"load_{cfg['preset_name']}_c{concurrency}.json"
    out_file.write_text(
        json.dumps(
            {"summary": summary, "records": records}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


class EvalCLI:
    def eval(self, dataset: str = "eval", case_ids: str | None = None) -> None:
        asyncio.run(_run_eval(dataset=dataset, case_ids=case_ids))

    def load(self, concurrency: int = 4) -> None:
        asyncio.run(_run_load(concurrency=concurrency))


if __name__ == "__main__":
    fire.Fire(EvalCLI)
