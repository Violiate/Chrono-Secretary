"""Full-link execution tracer for Fast/Slow dual-path routing, tools, solver, and guardrails."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import time
from typing import Any, Optional
import uuid

from sqlmodel import select

from backend.core.database import (
    AgentTrace,
    async_session_factory,
    datetime_to_iso,
)
from backend.core.schemas import LLMCallMetrics

logger = logging.getLogger(__name__)

_MAX_SESSION_TRACE_CACHE = 4096
_MAX_SUMMARY_LEN = 500


def _json_dumps(value: Any, fallback: str = "{}") -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return fallback


def _json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _summarize_value(value: Any, max_len: int = _MAX_SUMMARY_LEN) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = _json_dumps(value, fallback=str(value))
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


@dataclass
class TraceContext:
    """In-memory span accumulator for a single request trace."""

    trace_id: str
    channel: str = "web"
    sender_id: str = "default"
    user_input: str = ""
    path: str = "fast"
    thread_id: Optional[str] = None
    status: str = "running"
    nodes: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    solver_status: Optional[str] = None
    solver_latency_ms: Optional[float] = None
    memory_hits: list[dict[str, Any]] = field(default_factory=list)
    guardrail_events: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    snapshot: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    _started_perf: float = field(default_factory=time.perf_counter, repr=False)


class AgentTracer:
    """Records agent execution traces and persists them to SQLite ``agent_traces``."""

    def __init__(self) -> None:
        self._last_trace_ids: OrderedDict[tuple[str, str], str] = OrderedDict()

    @staticmethod
    def _normalize_channel(channel: Any) -> str:
        return str(getattr(channel, "value", channel) or "web")

    def _remember_last_trace(self, channel: str, sender_id: str, trace_id: str) -> None:
        key = (self._normalize_channel(channel), str(sender_id or "default"))
        if key in self._last_trace_ids:
            self._last_trace_ids.move_to_end(key)
        self._last_trace_ids[key] = trace_id
        while len(self._last_trace_ids) > _MAX_SESSION_TRACE_CACHE:
            self._last_trace_ids.popitem(last=False)

    def get_last_trace_id(self, channel: Any, sender_id: str) -> Optional[str]:
        key = (self._normalize_channel(channel), str(sender_id or "default"))
        return self._last_trace_ids.get(key)

    def start_trace(
        self,
        channel: Any = "web",
        sender_id: str = "default",
        user_input: str = "",
        path: Any = "fast",
        thread_id: Optional[str] = None,
    ) -> TraceContext:
        channel_str = self._normalize_channel(channel)
        sender_str = str(sender_id or "default")
        path_str = str(getattr(path, "value", path) or "fast")
        trace_id = uuid.uuid4().hex
        ctx = TraceContext(
            trace_id=trace_id,
            channel=channel_str,
            sender_id=sender_str,
            user_input=str(user_input or ""),
            path=path_str,
            thread_id=str(thread_id) if thread_id is not None else None,
            status="running",
            created_at=datetime.now(),
        )
        self._remember_last_trace(channel_str, sender_str, trace_id)
        return ctx

    def record_node(
        self,
        ctx: TraceContext,
        node_name: str,
        duration_ms: float = 0.0,
        detail: Any = None,
    ) -> None:
        ctx.nodes.append(
            {
                "node": str(node_name),
                "duration_ms": round(max(0.0, float(duration_ms)), 3),
                "detail": detail,
            }
        )

    def record_tool_call(
        self,
        ctx: TraceContext,
        tool: str,
        tier: Any,
        args_summary: Any = "",
        result_summary: Any = "",
        allowed: bool = True,
        blocked_reason: Optional[str] = None,
        latency_ms: float = 0.0,
    ) -> None:
        tier_str = str(getattr(tier, "value", tier) or "")
        ctx.tool_calls.append(
            {
                "tool": str(tool),
                "tier": tier_str,
                "args_summary": _summarize_value(args_summary),
                "result_summary": _summarize_value(result_summary),
                "allowed": bool(allowed),
                "blocked_reason": str(blocked_reason) if blocked_reason else None,
                "latency_ms": round(max(0.0, float(latency_ms)), 3),
            }
        )

    def record_guardrail_event(
        self,
        ctx: TraceContext,
        event_type: str,
        detail: Any = None,
    ) -> None:
        ctx.guardrail_events.append(
            {
                "event_type": str(event_type),
                "detail": detail,
                "timestamp": datetime_to_iso(datetime.now()),
            }
        )

    def record_llm_usage(self, ctx: TraceContext, metrics: LLMCallMetrics) -> None:
        prompt = max(0, int(metrics.prompt_tokens or 0))
        completion = max(0, int(metrics.completion_tokens or 0))
        total = max(0, int(metrics.total_tokens or (prompt + completion)))
        ctx.prompt_tokens += prompt
        ctx.completion_tokens += completion
        ctx.total_tokens += total
        ctx.estimated_cost_usd = round(
            float(ctx.estimated_cost_usd) + max(0.0, float(metrics.estimated_cost_usd or 0.0)),
            8,
        )

    def record_solver(
        self,
        ctx: TraceContext,
        solver_status: Optional[str],
        solver_latency_ms: Optional[float] = None,
    ) -> None:
        ctx.solver_status = str(solver_status) if solver_status is not None else None
        if solver_latency_ms is not None:
            ctx.solver_latency_ms = round(max(0.0, float(solver_latency_ms)), 3)

    def record_memory_hits(self, ctx: TraceContext, hits: list[dict[str, Any]]) -> None:
        ctx.memory_hits = list(hits or [])

    def set_snapshot(self, ctx: TraceContext, snapshot: dict[str, Any]) -> None:
        ctx.snapshot = dict(snapshot or {})

    async def finish_trace(self, ctx: TraceContext, status: str = "completed") -> AgentTrace:
        ctx.status = str(status or "completed")
        if ctx.total_latency_ms <= 0.0:
            ctx.total_latency_ms = round(
                max(0.0, (time.perf_counter() - ctx._started_perf) * 1000.0),
                3,
            )
        else:
            ctx.total_latency_ms = round(float(ctx.total_latency_ms), 3)

        self._remember_last_trace(ctx.channel, ctx.sender_id, ctx.trace_id)

        nodes_json = _json_dumps(ctx.nodes, "[]")
        tool_calls_json = _json_dumps(ctx.tool_calls, "[]")
        memory_hits_json = _json_dumps(ctx.memory_hits, "[]")
        guardrail_events_json = _json_dumps(ctx.guardrail_events, "[]")
        snapshot_json = _json_dumps(ctx.snapshot, "{}")

        async with async_session_factory() as session:
            result = await session.exec(
                select(AgentTrace).where(AgentTrace.trace_id == ctx.trace_id)
            )
            row = result.first()
            if row is None:
                row = AgentTrace(
                    trace_id=ctx.trace_id,
                    thread_id=ctx.thread_id,
                    channel=ctx.channel,
                    sender_id=ctx.sender_id,
                    user_input=ctx.user_input,
                    path=ctx.path,
                    status=ctx.status,
                    nodes_json=nodes_json,
                    tool_calls_json=tool_calls_json,
                    solver_status=ctx.solver_status,
                    solver_latency_ms=ctx.solver_latency_ms,
                    memory_hits_json=memory_hits_json,
                    prompt_tokens=ctx.prompt_tokens,
                    completion_tokens=ctx.completion_tokens,
                    total_tokens=ctx.total_tokens,
                    estimated_cost_usd=ctx.estimated_cost_usd,
                    total_latency_ms=ctx.total_latency_ms,
                    guardrail_events_json=guardrail_events_json,
                    snapshot_json=snapshot_json,
                    created_at=ctx.created_at,
                )
            else:
                row.thread_id = ctx.thread_id
                row.channel = ctx.channel
                row.sender_id = ctx.sender_id
                row.user_input = ctx.user_input
                row.path = ctx.path
                row.status = ctx.status
                row.nodes_json = nodes_json
                row.tool_calls_json = tool_calls_json
                row.solver_status = ctx.solver_status
                row.solver_latency_ms = ctx.solver_latency_ms
                row.memory_hits_json = memory_hits_json
                row.prompt_tokens = ctx.prompt_tokens
                row.completion_tokens = ctx.completion_tokens
                row.total_tokens = ctx.total_tokens
                row.estimated_cost_usd = ctx.estimated_cost_usd
                row.total_latency_ms = ctx.total_latency_ms
                row.guardrail_events_json = guardrail_events_json
                row.snapshot_json = snapshot_json

            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    @staticmethod
    def serialize_trace(row: AgentTrace) -> dict[str, Any]:
        return {
            "id": row.id,
            "trace_id": row.trace_id,
            "thread_id": row.thread_id,
            "channel": row.channel,
            "sender_id": row.sender_id,
            "user_input": row.user_input,
            "path": row.path,
            "status": row.status,
            "nodes": _json_loads(row.nodes_json, []),
            "tool_calls": _json_loads(row.tool_calls_json, []),
            "solver_status": row.solver_status,
            "solver_latency_ms": row.solver_latency_ms,
            "memory_hits": _json_loads(row.memory_hits_json, []),
            "prompt_tokens": row.prompt_tokens,
            "completion_tokens": row.completion_tokens,
            "total_tokens": row.total_tokens,
            "estimated_cost_usd": row.estimated_cost_usd,
            "total_latency_ms": row.total_latency_ms,
            "guardrail_events": _json_loads(row.guardrail_events_json, []),
            "snapshot": _json_loads(row.snapshot_json, {}),
            "created_at": datetime_to_iso(row.created_at),
        }

    async def list_traces(
        self,
        limit: int = 50,
        path: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit or 50)))
        stmt = select(AgentTrace)
        if path:
            stmt = stmt.where(AgentTrace.path == str(path))
        stmt = stmt.order_by(AgentTrace.created_at.desc(), AgentTrace.id.desc()).limit(safe_limit)
        async with async_session_factory() as session:
            result = await session.exec(stmt)
            rows = list(result.all())
        return [self.serialize_trace(row) for row in rows]

    async def get_trace(self, trace_id: str) -> Optional[dict[str, Any]]:
        if not trace_id:
            return None
        async with async_session_factory() as session:
            result = await session.exec(
                select(AgentTrace).where(AgentTrace.trace_id == str(trace_id))
            )
            row = result.first()
        if row is None:
            return None
        return self.serialize_trace(row)


agent_tracer = AgentTracer()

__all__ = [
    "AgentTracer",
    "TraceContext",
    "agent_tracer",
]
