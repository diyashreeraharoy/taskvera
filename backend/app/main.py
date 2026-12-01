from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.database.connection import Base, engine
import app.models  # makes sure all tables are known
from app.routers import auth

Base.metadata.create_all(bind=engine)  # creates missing tables in Neon

app = FastAPI(
    title="Taskvera API",
    description="Backend for Taskvera, your personal AI staff.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)


@app.get("/")
def health():
    return {"status": "ok"}