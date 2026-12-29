"""Account connections API: status, connect/reconnect/disconnect, Naukri resume refresh history."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.services.connections.manager import ConnectionError, manager

router = APIRouter(prefix="/api/connections", tags=["connections"])
PLATFORMS = ("naukri", "linkedin")


def _manager(platform: str):
    if platform not in PLATFORMS:
        raise HTTPException(status_code=404, detail=f"Unknown platform {platform!r}")
    return manager(platform)


@router.get("")
def list_connections() -> dict[str, Any]:
    items = [manager(p).status() for p in PLATFORMS]
    return {"connections": items, "needs_action": [i["platform"] for i in items if i["needs_action"]]}


@router.get("/{platform}")
def get_connection(platform: str) -> dict[str, Any]:
    return _manager(platform).status()


@router.post("/{platform}/connect")
def connect(platform: str) -> dict[str, Any]:
    try:
        return _manager(platform).connect()
    except ConnectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{platform}/reconnect")
def reconnect(platform: str) -> dict[str, Any]:
    return connect(platform)


@router.post("/{platform}/disconnect")
def disconnect(platform: str) -> dict[str, Any]:
    return _manager(platform).disconnect()


@router.post("/naukri/refresh-resume")
def retry_refresh() -> dict[str, Any]:
    try:
        return manager("naukri").retry_refresh()
    except ConnectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/naukri/refresh-attempts")
def refresh_attempts(limit: int = 20) -> dict[str, Any]:
    return {"attempts": manager("naukri").history(min(max(limit, 1), 200))}
