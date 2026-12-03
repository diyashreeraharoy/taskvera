from pydantic import BaseModel


class GoogleAuthUrl(BaseModel):
    authorization_url: str


class GoogleStatus(BaseModel):
    connected: bool
    email: str | None = None
    scopes: list[str] = []