"""Official MCP Streamable HTTP server exposing Chrono Secretary scheduling & memory tools."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import hmac
import json
import logging
import os
from typing import Any, AsyncIterator
import uuid

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from backend.core.config_manager import config_manager
from backend.core.database import as_naive_datetime, datetime_to_iso
from backend.core.repository import repo
from backend.core.schemas import (
    CalendarBusySlot,
    SchedulingProblemSpec,
    SolverBlockSpec,
)

logger = logging.getLogger(__name__)

# Disable DNS rebinding Host-header rejection so TestClient/ASGITransport and
# reverse-proxied deployments work cleanly behind our Bearer Auth ASGI middleware.
mcp_server = FastMCP(
    "chrono-secretary",
    streamable_http_path="/",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

_current_streamable_app: Any = None


def _ensure_streamable_app(*, force_reset: bool = False) -> Any:
    """Create or refresh the underlying FastMCP StreamableHTTP Starlette app."""
    global _current_streamable_app
    if force_reset:
        mcp_server._session_manager = None  # noqa: SLF001
        _current_streamable_app = None
    if _current_streamable_app is None or mcp_server._session_manager is None:  # noqa: SLF001
        _current_streamable_app = mcp_server.streamable_http_app()
    return _current_streamable_app


def _expected_mcp_bearer_token() -> str:
    """Resolve the active Bearer token for /mcp (mcp_bearer_token -> admin_password)."""
    mcp_tok = str(config_manager.get("mcp_bearer_token", "") or "").strip()
    if mcp_tok:
        return mcp_tok
    env_mcp = os.environ.get("CHRONO_MCP_BEARER_TOKEN", "").strip()
    if env_mcp:
        return env_mcp
    env_admin = os.environ.get("CHRONO_ADMIN_PASSWORD", "").strip()
    if env_admin:
        return env_admin
    return str(config_manager.get("admin_password", "") or "").strip()


class _MCPBearerAuthMiddleware:
    """ASGI middleware enforcing Bearer authentication and normalizing mount root path."""

    def __init__(self) -> None:
        _ensure_streamable_app()

    @staticmethod
    def _extract_bearer(scope: dict[str, Any]) -> str:
        for raw_key, raw_val in scope.get("headers") or ():
            if raw_key.lower() == b"authorization":
                text = raw_val.decode("latin-1").strip()
                if text.lower().startswith("bearer "):
                    return text[7:].strip()
                return ""
        return ""

    @staticmethod
    async def _send_unauthorized(send: Any) -> None:
        body = json.dumps(
            {"detail": "Unauthorized: invalid or missing MCP bearer token"},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            expected = _expected_mcp_bearer_token()
            if expected:
                provided = self._extract_bearer(scope)
                if not provided or not hmac.compare_digest(
                    provided.encode("utf-8"),
                    expected.encode("utf-8"),
                ):
                    await self._send_unauthorized(send)
                    return
            # Normalize empty mount path (e.g. /mcp without trailing slash) to "/"
            if not scope.get("path"):
                scope = dict(scope, path="/")

        inner_app = _ensure_streamable_app()
        await inner_app(scope, receive, send)


def create_mcp_asgi_app() -> Any:
    """Create the Bearer-authenticated ASGI app suitable for ``app.mount('/mcp', ...)``."""
    _ensure_streamable_app()
    return _MCPBearerAuthMiddleware()


@asynccontextmanager
async def mcp_lifespan() -> AsyncIterator[None]:
    """Run FastMCP StreamableHTTPSessionManager inside FastAPI's lifespan."""
    existing_mgr = mcp_server._session_manager  # noqa: SLF001
    already_used = existing_mgr is not None and getattr(existing_mgr, "_has_started", False)
    _ensure_streamable_app(force_reset=already_used)
    async with mcp_server.session_manager.run():
        yield


# --------------------------------------------------------------------------- #
# Helper utilities (strictly lazy imports of Wave 2 modules)
# --------------------------------------------------------------------------- #

async def _lazy_list_events(start: datetime, end: datetime) -> list[dict[str, Any]]:
    from backend.calendars.manager import calendar_manager

    if hasattr(calendar_manager, "list_events"):
        events = await calendar_manager.list_events(start, end, include_local=True)
        out: list[dict[str, Any]] = []
        for ev in events:
            out.append(
                {
                    "provider": ev.provider,
                    "uid": ev.uid,
                    "title": ev.title,
                    "description": ev.description,
                    "start_time": datetime_to_iso(ev.start_time),
                    "end_time": datetime_to_iso(ev.end_time),
                    "status": ev.status,
                    "task_id": ev.task_id,
                    "rrule_str": ev.rrule_str,
                }
            )
        return out

    # Fallback when calendar_manager.list_events is unavailable
    tasks = await repo.list_tasks(status="pending")
    out = []
    for task in tasks:
        t_start = as_naive_datetime(task.start_time or task.deadline)
        if t_start is None:
            continue
        t_end = as_naive_datetime(task.end_time) or (t_start + timedelta(minutes=30))
        if t_end >= start and t_start <= end:
            out.append(
                {
                    "provider": "local",
                    "uid": f"local-task-{task.id}",
                    "title": task.title,
                    "description": task.description,
                    "start_time": datetime_to_iso(t_start),
                    "end_time": datetime_to_iso(t_end),
                    "status": task.status,
                    "task_id": task.id,
                    "rrule_str": task.rrule_str,
                }
            )
    return out


async def _lazy_get_freebusy(start: datetime, end: datetime) -> list[CalendarBusySlot]:
    from backend.calendars.manager import calendar_manager

    if hasattr(calendar_manager, "get_freebusy"):
        return await calendar_manager.get_freebusy(start, end, include_local=True)

    tasks = await repo.list_tasks(status="pending", task_type="schedule")
    slots: list[CalendarBusySlot] = []
    for task in tasks:
        t_start = as_naive_datetime(task.start_time)
        if t_start is None:
            continue
        t_end = as_naive_datetime(task.end_time) or (t_start + timedelta(minutes=30))
        if t_end > start and t_start < end:
            slots.append(
                CalendarBusySlot(
                    provider="local",
                    uid=f"local-task-{task.id}",
                    title=task.title,
                    start_time=t_start,
                    end_time=t_end,
                    is_all_day=False,
                    movable=True,
                    status="confirmed",
                )
            )
    return slots


# --------------------------------------------------------------------------- #
# 5 Standard MCP Tools (SPEC §5.8)
# --------------------------------------------------------------------------- #

@mcp_server.tool()
async def list_schedule_window(start_iso: str, end_iso: str) -> list[dict[str, Any]]:
    """List scheduled tasks and external calendar events within [start_iso, end_iso]."""
    start = as_naive_datetime(start_iso)
    end = as_naive_datetime(end_iso)
    if start is None or end is None:
        raise ValueError("start_iso and end_iso must be valid ISO datetime strings")
    if end < start:
        raise ValueError("end_iso must be >= start_iso")
    return await _lazy_list_events(start, end)


@mcp_server.tool()
async def check_freebusy(start_iso: str, end_iso: str) -> list[dict[str, Any]]:
    """Return busy intervals across local schedule tasks and enabled remote calendars."""
    start = as_naive_datetime(start_iso)
    end = as_naive_datetime(end_iso)
    if start is None or end is None:
        raise ValueError("start_iso and end_iso must be valid ISO datetime strings")
    if end < start:
        raise ValueError("end_iso must be >= start_iso")
    slots = await _lazy_get_freebusy(start, end)
    return [
        {
            "provider": slot.provider,
            "uid": slot.uid,
            "title": slot.title,
            "start_time": datetime_to_iso(slot.start_time),
            "end_time": datetime_to_iso(slot.end_time),
            "is_all_day": slot.is_all_day,
            "movable": slot.movable,
            "status": slot.status,
        }
        for slot in slots
    ]


@mcp_server.tool()
async def plan_and_solve_schedule(
    tasks_json: str,
    window_start_iso: str,
    window_end_iso: str,
) -> dict[str, Any]:
    """Run the CP-SAT neuro-symbolic scheduler on a JSON task list inside a time window."""
    window_start = as_naive_datetime(window_start_iso)
    window_end = as_naive_datetime(window_end_iso)
    if window_start is None or window_end is None or window_end <= window_start:
        return {
            "status": "ERROR",
            "solve_time_ms": 0.0,
            "placements": [],
            "error_message": "Invalid scheduling window: window_end_iso must be after window_start_iso",
        }

    try:
        raw_parsed = json.loads(tasks_json) if isinstance(tasks_json, str) else tasks_json
    except Exception as exc:
        return {
            "status": "ERROR",
            "solve_time_ms": 0.0,
            "placements": [],
            "error_message": f"Invalid tasks_json: {exc}",
        }

    if isinstance(raw_parsed, dict) and "tasks" in raw_parsed:
        raw_tasks = raw_parsed["tasks"]
    elif isinstance(raw_parsed, dict):
        raw_tasks = [raw_parsed]
    elif isinstance(raw_parsed, list):
        raw_tasks = raw_parsed
    else:
        return {
            "status": "ERROR",
            "solve_time_ms": 0.0,
            "placements": [],
            "error_message": "tasks_json must be a JSON list of task specs",
        }

    block_specs: list[SolverBlockSpec] = []
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, dict):
            continue
        payload = dict(item)
        payload.setdefault("block_id", f"mcp_block_{idx}_{uuid.uuid4().hex[:6]}")
        payload.setdefault("title", f"Task {idx + 1}")
        payload.setdefault("duration_minutes", 60)
        if payload.get("earliest_start"):
            payload["earliest_start"] = as_naive_datetime(payload["earliest_start"])
        if payload.get("deadline"):
            payload["deadline"] = as_naive_datetime(payload["deadline"])
        block_specs.append(SolverBlockSpec.model_validate(payload))

    busy_slots = await _lazy_get_freebusy(window_start, window_end)
    raw_sleep_start = config_manager.get("agent_sleep_start_hour", 23)
    raw_sleep_end = config_manager.get("agent_sleep_end_hour", 7)
    sleep_start = int(23 if raw_sleep_start is None or raw_sleep_start == "" else raw_sleep_start)
    sleep_end = int(7 if raw_sleep_end is None or raw_sleep_end == "" else raw_sleep_end)

    spec = SchedulingProblemSpec(
        window_start=window_start,
        window_end=window_end,
        sleep_start_hour=max(0, min(23, sleep_start)),
        sleep_end_hour=max(0, min(23, sleep_end)),
        tasks=block_specs,
        fixed_busy_slots=busy_slots,
    )

    from backend.agent import solver as solver_mod

    if hasattr(solver_mod, "neuro_solver"):
        result = solver_mod.neuro_solver.solve(spec)
    elif hasattr(solver_mod, "NeuroSymbolicSolver"):
        result = solver_mod.NeuroSymbolicSolver().solve(spec)
    elif callable(getattr(solver_mod, "solve_schedule", None)):
        result = solver_mod.solve_schedule(spec)
    else:
        raise RuntimeError("backend.agent.solver does not expose neuro_solver / NeuroSymbolicSolver")

    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return dict(result)


@mcp_server.tool()
async def query_deadlines(within_hours: int = 72) -> list[dict[str, Any]]:
    """Query pending deadlines due within the next ``within_hours`` hours (plus recent overdue)."""
    hours = max(1, int(within_hours or 72))
    now = datetime.now().replace(microsecond=0)
    horizon = now + timedelta(hours=hours)
    tasks = await repo.get_pending_tasks_sorted()

    results: list[dict[str, Any]] = []
    for task in tasks:
        if task.deadline is None:
            continue
        ddl = as_naive_datetime(task.deadline)
        if ddl is None or ddl > horizon:
            continue
        remaining_hours = round((ddl - now).total_seconds() / 3600.0, 2)
        results.append(
            {
                "id": task.id,
                "title": task.title,
                "description": task.description,
                "task_type": task.task_type,
                "deadline": datetime_to_iso(ddl),
                "start_time": datetime_to_iso(task.start_time),
                "status": task.status,
                "overdue": ddl < now,
                "hours_remaining": remaining_hours,
            }
        )
    return results


@mcp_server.tool()
async def recall_user_preferences(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Recall user scheduling preferences and habits from hierarchical memory."""
    from backend.agent.memory import memory_manager

    k = max(1, min(20, int(top_k or 5)))
    hits = await memory_manager.recall(sender_id="default", query=str(query or ""), top_k=k)
    return list(hits or [])


__all__ = [
    "create_mcp_asgi_app",
    "mcp_lifespan",
    "mcp_server",
]
