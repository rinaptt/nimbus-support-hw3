import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_base_url: str
    llm_api_key: str
    embedding_mode: str = "fastembed"
    config: str = "baseline"

    postgres_user: str = "nimbus"
    postgres_password: str = "nimbus"
    postgres_db: str = "nimbus_support"
    postgres_port: int = 5432
    domain_port: int = 8001
    agent_port: int = 8000

    token_alice: str = "alice_aurora_user"
    token_anton: str = "anton_aurora_user"
    token_olga: str = "olga_aurora_operator"
    token_boris: str = "boris_borealis_user"

    @property
    def database_url(self) -> str:
        return f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}@postgres:5432/{self.postgres_db}"

    @property
    def domain_api_url(self) -> str:
        return f"http://domain:{self.domain_port}"

    @property
    def agent_api_url(self) -> str:
        return f"http://localhost:{self.agent_port}"

    @property
    def user_tokens(self) -> dict[str, str]:
        return {
            "alice": self.token_alice,
            "anton": self.token_anton,
            "olga": self.token_olga,
            "boris": self.token_boris,
        }


env_settings = EnvSettings()


@lru_cache(maxsize=4)
def get_cfg(preset: str | None = None) -> dict[str, Any]:
    active_preset = preset or env_settings.config
    conf_dir = str(ROOT_DIR / "conf")
    with initialize_config_dir(version_base=None, config_dir=conf_dir):
        cfg = compose(config_name="config", overrides=[f"preset={active_preset}"])
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def load_system_prompt(rel_path: str) -> tuple[str, str]:
    text = (ROOT_DIR / rel_path).read_text(encoding="utf-8").strip()
    ver = f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}"
    return text, ver


def load_tools_schema(rel_path: str) -> tuple[list[dict[str, Any]], str]:
    schema = json.loads((ROOT_DIR / rel_path).read_text(encoding="utf-8"))
    canonical = json.dumps(schema, sort_keys=True, ensure_ascii=False)
    ver = f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:8]}"
    return schema, ver


@lru_cache(maxsize=1)
def get_corpus_version(rel_path: str = "data/knowledge.jsonl") -> str:
    raw = (ROOT_DIR / rel_path).read_bytes()
    return f"sha256:{hashlib.sha256(raw).hexdigest()[:8]}"
