from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from nimbus.core.config import env_settings
from nimbus.core.schemas import Identity

security = HTTPBearer(auto_error=False)


def _build_token_map() -> dict[str, Identity]:
    return {
        env_settings.token_alice: Identity(user_id="alice", tenant_id="aurora"),
        env_settings.token_anton: Identity(user_id="anton", tenant_id="aurora"),
        env_settings.token_olga: Identity(user_id="olga", tenant_id="aurora"),
        env_settings.token_boris: Identity(user_id="boris", tenant_id="borealis"),
    }


def get_current_identity(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(security)
    ] = None,
) -> Identity:
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing access token",
        )
    identity = _build_token_map().get(credentials.credentials)
    if not identity:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token"
        )
    return identity


def get_namespace(
    x_test_namespace: Annotated[str | None, Header(alias="X-Test-Namespace")] = None,
) -> str:
    return x_test_namespace or "default"
