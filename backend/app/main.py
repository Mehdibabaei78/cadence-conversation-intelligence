"""FastAPI application entrypoint for Cadence Conversation Intelligence."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import (
    routes_ami,
    routes_library,
    routes_meetings,
    routes_realtime,
    routes_system,
    routes_tts,
)
from app.config import settings
from app.database import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    await init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="End-to-end Conversation Intelligence platform powered by AMI Meeting Corpus.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_system.router)
app.include_router(routes_meetings.router)
app.include_router(routes_ami.router)
app.include_router(routes_library.router)
app.include_router(routes_tts.router)
app.include_router(routes_realtime.router)

app.mount("/media", StaticFiles(directory=str(settings.media_dir)), name="media")
app.mount("/ami-media", StaticFiles(directory=str(settings.ami_dir / "samples")), name="ami-media")
app.mount("/library-media", StaticFiles(directory=str(settings.library_dir)), name="library-media")
