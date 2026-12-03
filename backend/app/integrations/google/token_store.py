from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.encryption import encrypt, decrypt
from app.integrations.google.oauth import refresh_access_token
from app.models.connected_account import ConnectedAccount


def _expiry(tokens: dict) -> datetime:
    seconds = int(tokens.get("expires_in", 3600))
    return datetime.now(timezone.utc) + timedelta(seconds=seconds)


def get_google_account(db: Session, user_id: int) -> ConnectedAccount | None:
    return (
        db.query(ConnectedAccount)
        .filter(
            ConnectedAccount.user_id == user_id,
            ConnectedAccount.provider == "google",
        )
        .first()
    )


def save_tokens(
    db: Session, user_id: int, tokens: dict, email: str | None
) -> ConnectedAccount:
    account = get_google_account(db, user_id)
    if account is None:
        account = ConnectedAccount(user_id=user_id, provider="google")
        db.add(account)

    account.access_token_enc = encrypt(tokens["access_token"])
    # Google may not send a refresh key again; keep the old one in that case
    if tokens.get("refresh_token"):
        account.refresh_token_enc = encrypt(tokens["refresh_token"])
    account.token_expires_at = _expiry(tokens)
    account.scopes = tokens.get("scope", "")
    if email:
        account.account_email = email

    db.commit()
    return account


def get_valid_access_token(db: Session, user_id: int) -> str:
    """Return a working Google access key for this user, renewing it if old.
    Gmail and Calendar code should always get the key from here."""
    account = get_google_account(db, user_id)
    if account is None:
        raise HTTPException(status_code=409, detail="Google is not connected")

    # still fresh (with a 60 second safety margin)?
    if account.token_expires_at - timedelta(seconds=60) > datetime.now(timezone.utc):
        return decrypt(account.access_token_enc)

    if not account.refresh_token_enc:
        raise HTTPException(
            status_code=409, detail="Google connection expired. Please reconnect."
        )

    tokens = refresh_access_token(decrypt(account.refresh_token_enc))
    account.access_token_enc = encrypt(tokens["access_token"])
    account.token_expires_at = _expiry(tokens)
    db.commit()
    return tokens["access_token"]