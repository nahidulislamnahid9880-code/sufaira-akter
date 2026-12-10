import hashlib
import hmac
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from app.config import Settings, get_settings

bearer_scheme = HTTPBearer(auto_error=False)


def hash_token_for_logs(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def verify_client_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> str:
    configured_tokens = settings.parsed_client_tokens()
    if not configured_tokens:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server authentication tokens are not configured. Set SUFAIRA_CLIENT_TOKENS in backend environment.",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided = credentials.credentials.strip()
    is_valid = any(hmac.compare_digest(provided, expected) for expected in configured_tokens)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid client access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    request.state.token_id = hash_token_for_logs(provided)
    return request.state.token_id
