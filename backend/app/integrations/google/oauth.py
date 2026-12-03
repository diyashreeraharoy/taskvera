from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import HTTPException

from app.config import settings

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"

BASE_SCOPES = ["openid", "email"]
SERVICE_SCOPES = {
    "gmail": "https://www.googleapis.com/auth/gmail.readonly",
    "calendar": "https://www.googleapis.com/auth/calendar.events",
}


def check_configured() -> None:
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=503, detail="Google is not configured on the server"
        )


def _state_key() -> str:
    # a different key from login tokens, so a "state" can never work as a login token
    return settings.SECRET_KEY + ":google-state"


def create_state(user_id: int) -> str:
    payload = {
        "sub": str(user_id),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=10),
    }
    return jwt.encode(payload, _state_key(), algorithm=settings.ALGORITHM)


def read_state(state: str) -> int:
    try:
        payload = jwt.decode(state, _state_key(), algorithms=[settings.ALGORITHM])
        return int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or expired state")


def build_auth_url(user_id: int, services: list[str]) -> str:
    scopes = BASE_SCOPES + [SERVICE_SCOPES[s] for s in services]
    params = {
        "client_id": settings.GOOGLE_CLIENT_ID,
        "redirect_uri": settings.GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": " ".join(scopes),
        "access_type": "offline",   # gives us a refresh key
        "prompt": "consent",        # always show the permission screen
        "include_granted_scopes": "true",
        "state": create_state(user_id),
    }
    return f"{AUTH_URL}?{urlencode(params)}"


def _post_token(data: dict) -> dict:
    try:
        response = httpx.post(TOKEN_URL, data=data, timeout=15)
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Could not reach Google")
    if response.status_code != 200:
        raise HTTPException(
            status_code=400,
            detail="Google rejected the request. Please reconnect Google.",
        )
    return response.json()


def exchange_code(code: str) -> dict:
    """Swap the one-time code from Google for the user's keys."""
    return _post_token(
        {
            "code": code,
            "client_id": settings.GOOGLE_CLIENT_ID,
            "client_secret": settings.GOOGLE_CLIENT_SECRET,
            "redirect_uri": settings.GOOGLE_REDIRECT_URI,
            "grant_type": "authorization_code",
        }
    )


def refresh_access_token(refresh_token: str) -> dict:
    """Use the refresh key to get a new access key."""
    return _post_token(
        {
            "refresh_token": refresh_token,
            "client_id": settings.GOOGLE_CLIENT_ID,
            "client_secret": settings.GOOGLE_CLIENT_SECRET,
            "grant_type": "refresh_token",
        }
    )


def get_userinfo(access_token: str) -> dict:
    try:
        response = httpx.get(
            USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        if response.status_code == 200:
            return response.json()
    except httpx.HTTPError:
        pass
    return {}


def revoke_token(token: str) -> None:
    try:
        httpx.post(REVOKE_URL, data={"token": token}, timeout=15)
    except httpx.HTTPError:
        pass