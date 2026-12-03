from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException
from app.config import settings


def _fernet() -> Fernet:
    if not settings.ENCRYPTION_KEY:
        raise HTTPException(status_code=503, detail="Encryption key is not configured")
    return Fernet(settings.ENCRYPTION_KEY.encode())


def encrypt(text: str) -> str:
    """Lock text so it is unreadable without ENCRYPTION_KEY."""
    return _fernet().encrypt(text.encode()).decode()


def decrypt(locked_text: str) -> str:
    """Unlock text that was locked with encrypt()."""
    try:
        return _fernet().decrypt(locked_text.encode()).decode()
    except InvalidToken:
        raise HTTPException(
            status_code=409,
            detail="Saved Google connection can't be read. Please reconnect Google.",
        )