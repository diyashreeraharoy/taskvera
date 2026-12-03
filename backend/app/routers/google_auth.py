from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.core.encryption import decrypt
from app.database.connection import get_db
from app.dependencies import get_current_user
from app.integrations.google.oauth import (
    SERVICE_SCOPES,
    build_auth_url,
    check_configured,
    exchange_code,
    get_userinfo,
    read_state,
    revoke_token,
)
from app.integrations.google.token_store import get_google_account, save_tokens
from app.models.user import User
from app.schemas.google import GoogleAuthUrl, GoogleStatus

router = APIRouter(tags=["Google"])

# the path part of your GOOGLE_REDIRECT_URI, so the route always matches it
CALLBACK_PATH = urlparse(settings.GOOGLE_REDIRECT_URI).path or "/google/callback"


@router.get("/google/connect", response_model=GoogleAuthUrl)
def connect_google(
    services: str = "gmail,calendar",
    current_user: User = Depends(get_current_user),
):
    """Step 1: the website calls this, then sends the browser to the URL."""
    check_configured()
    wanted = [s.strip() for s in services.split(",") if s.strip()]
    if not wanted or any(s not in SERVICE_SCOPES for s in wanted):
        raise HTTPException(
            status_code=400,
            detail=f"services must be from: {', '.join(SERVICE_SCOPES)}",
        )
    return GoogleAuthUrl(authorization_url=build_auth_url(current_user.id, wanted))


@router.get(CALLBACK_PATH, include_in_schema=False)
def google_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: Session = Depends(get_db),
):
    """Step 2: Google sends the browser back here after the user clicks Allow."""
    settings_page = f"{settings.FRONTEND_URL}/settings"

    if error or not code or not state:
        return RedirectResponse(
            f"{settings_page}?google=error", status_code=status.HTTP_302_FOUND
        )

    check_configured()
    user_id = read_state(state)            # which user started this?
    tokens = exchange_code(code)           # swap code for keys
    info = get_userinfo(tokens["access_token"])
    save_tokens(db, user_id, tokens, info.get("email"))

    return RedirectResponse(
        f"{settings_page}?google=connected", status_code=status.HTTP_302_FOUND
    )


@router.get("/google/status", response_model=GoogleStatus)
def google_status(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    account = get_google_account(db, current_user.id)
    if account is None:
        return GoogleStatus(connected=False)
    return GoogleStatus(
        connected=True,
        email=account.account_email,
        scopes=account.scopes.split(),
    )


@router.delete("/google/disconnect", status_code=status.HTTP_204_NO_CONTENT)
def disconnect_google(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    account = get_google_account(db, current_user.id)
    if account is not None:
        try:
            locked = account.refresh_token_enc or account.access_token_enc
            revoke_token(decrypt(locked))  # tell Google to cancel the keys
        except HTTPException:
            pass  # even if we can't unlock them, still remove our copy
        db.delete(account)
        db.commit()