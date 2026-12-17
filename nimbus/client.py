import asyncio
import json
import uuid

import fire
import httpx

from nimbus.core.config import env_settings


async def _stream_chat(
    session_id: str, text: str, user: str = "alice", key: str | None = None
) -> None:
    token = env_settings.user_tokens[user]
    headers = {
        "Authorization": f"Bearer {token}",
        "Idempotency-Key": key or f"cli-{uuid.uuid4().hex[:8]}",
    }
    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=60.0
    ) as client:
        async with client.stream(
            "POST",
            "/chat/stream",
            json={"session_id": session_id, "text": text},
            headers=headers,
        ) as resp:
            if resp.status_code != 200:
                print(f"[HTTP {resp.status_code}] {await resp.aread()}")
                return
            cur_ev = "message"
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    cur_ev = line.removeprefix("event: ").strip()
                elif line.startswith("data: "):
                    data = json.loads(line.removeprefix("data: "))
                    if cur_ev == "start":
                        print(
                            f"[start] request_id={data.get('request_id')} config={data.get('config_version')}"
                        )
                    elif cur_ev == "text":
                        print(data.get("content", ""), end="", flush=True)
                    elif cur_ev == "proposal":
                        print(f"\n[proposal] {json.dumps(data, ensure_ascii=False)}")
                    elif cur_ev == "finish":
                        print(
                            f"\n[finish] status={data.get('status')} ttft_ms={data.get('ttft_ms')} "
                            f"total_ms={data.get('total_duration_ms')} cost={data.get('estimated_cost')}"
                        )


async def _remember(key: str, value: str, user: str = "alice") -> None:
    headers = {"Authorization": f"Bearer {env_settings.user_tokens[user]}"}
    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=15.0
    ) as client:
        r = await client.post(
            "/memory", json={"memory_key": key, "value": value}, headers=headers
        )
        print(r.status_code, r.json())


async def _forget(key: str, user: str = "alice") -> None:
    headers = {"Authorization": f"Bearer {env_settings.user_tokens[user]}"}
    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=15.0
    ) as client:
        r = await client.delete(f"/memory/{key}", headers=headers)
        print(r.status_code, r.json())


async def _confirm(
    session_id: str,
    proposal_id: str,
    key: str | None = None,
    user: str = "alice",
    fault: str | None = None,
) -> None:
    headers = {"Authorization": f"Bearer {env_settings.user_tokens[user]}"}
    if fault:
        headers["X-Fault-Mode"] = fault
    idem = key or f"confirm-{proposal_id}"
    async with httpx.AsyncClient(
        base_url=env_settings.agent_api_url, timeout=15.0
    ) as client:
        r = await client.post(
            f"/proposals/{proposal_id}/confirm",
            json={"idempotency_key": idem},
            headers=headers,
        )
        print(r.status_code, r.text)


class NimbusCLI:
    def chat(
        self, session_id: str, text: str, user: str = "alice", key: str | None = None
    ) -> None:
        asyncio.run(_stream_chat(session_id, text, user=user, key=key))

    def remember(self, memory_key: str, value: str, user: str = "alice") -> None:
        asyncio.run(_remember(memory_key, value, user=user))

    def forget(self, memory_key: str, user: str = "alice") -> None:
        asyncio.run(_forget(memory_key, user=user))

    def confirm(
        self,
        session_id: str,
        proposal_id: str,
        key: str | None = None,
        user: str = "alice",
        fault: str | None = None,
    ) -> None:
        asyncio.run(_confirm(session_id, proposal_id, key=key, user=user, fault=fault))


if __name__ == "__main__":
    fire.Fire(NimbusCLI)
