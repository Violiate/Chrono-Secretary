"""Privacy-preserving A2A Agent Card & bounded-round blind slot negotiator."""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta
import logging
import math
from typing import Any, Awaitable, Callable, Optional
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, Field

from backend.core.config_manager import config_manager
from backend.core.database import as_naive_datetime, datetime_to_iso
from backend.core.repository import repo
from backend.core.schemas import AnonymizedSlotOffer, CalendarBusySlot

logger = logging.getLogger(__name__)

MAX_NEGOTIATION_ROUNDS = 3
_MAX_NEGOTIATION_SESSIONS = 1024
FORBIDDEN_PRIVACY_KEYS = frozenset(
    {
        "title",
        "description",
        "uid",
        "cal_event_uid",
        "task_id",
        "task_title",
        "event_title",
        "raw_payload",
    }
)


class PrivacyLeakageError(AssertionError, ValueError):
    """Raised when private schedule titles or forbidden metadata keys appear in outbound A2A JSON."""


class NegotiationSession(BaseModel):
    """Tracks bounded-round blind slot negotiation state."""

    session_id: str
    state: str = "submitted"  # submitted | working | input-required | completed | failed | canceled
    round_num: int = 0
    max_rounds: int = MAX_NEGOTIATION_ROUNDS
    duration_minutes: int = 60
    window_start: datetime
    window_end: datetime
    local_offers: list[AnonymizedSlotOffer] = Field(default_factory=list)
    peer_offers: list[AnonymizedSlotOffer] = Field(default_factory=list)
    agreed_slot: Optional[AnonymizedSlotOffer] = None
    top_slots: list[AnonymizedSlotOffer] = Field(default_factory=list)
    state_history: list[str] = Field(default_factory=lambda: ["submitted"])
    fallback_card: Optional[dict[str, Any]] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


def assert_zero_privacy_leakage(
    payload: Any,
    forbidden_titles: Optional[list[str]] = None,
) -> None:
    """Assert no private schedule keys or sensitive task titles appear in outbound A2A payloads."""

    def _walk(node: Any, path: str = "$") -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                key_lower = str(key).strip().lower()
                if key_lower in FORBIDDEN_PRIVACY_KEYS:
                    raise PrivacyLeakageError(
                        f"Privacy leakage detected: forbidden key '{key}' at {path}"
                    )
                _walk(val, f"{path}.{key}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(payload)

    if forbidden_titles:
        import json

        serialized = json.dumps(payload, ensure_ascii=False, default=str).lower()
        for raw_title in forbidden_titles:
            cleaned = str(raw_title or "").strip()
            if len(cleaned) < 2:
                continue
            if cleaned.lower() in serialized:
                raise PrivacyLeakageError(
                    f"Privacy leakage detected: sensitive title '{cleaned}' appeared in outbound JSON"
                )


def generate_human_fallback_card(
    *,
    duration_minutes: int,
    window_start: datetime,
    window_end: datetime,
    candidate_slots: Optional[list[AnonymizedSlotOffer]] = None,
    reason: str = "未能通过自动盲协商达成一致空闲时段，请人工确认以下备选时间：",
) -> dict[str, Any]:
    """Generate a privacy-preserving human-readable fallback scheduling card."""
    offers = list(candidate_slots or [])[:3]
    formatted_options: list[dict[str, Any]] = []
    for idx, slot in enumerate(offers, start=1):
        formatted_options.append(
            {
                "option": idx,
                "slot_id": slot.slot_id,
                "start_time": datetime_to_iso(slot.start_time),
                "end_time": datetime_to_iso(slot.end_time),
                "preference_score": round(float(slot.preference_score), 3),
                "relaxation_tier": int(slot.relaxation_tier),
            }
        )

    lines = [
        f"【人工协同日程确认卡】时长 {int(duration_minutes)} 分钟",
        f"协商窗口：{datetime_to_iso(window_start)} ~ {datetime_to_iso(window_end)}",
        reason,
    ]
    if formatted_options:
        for opt in formatted_options:
            lines.append(
                f"  - 备选 {opt['option']}: {opt['start_time']} ~ {opt['end_time']}"
            )
    else:
        lines.append("  - 当前窗口内暂无双方无冲突时段，请扩大协调时间范围或手动指定时间。")

    card = {
        "card_type": "human_fallback",
        "duration_minutes": int(duration_minutes),
        "window_start": datetime_to_iso(window_start),
        "window_end": datetime_to_iso(window_end),
        "options": formatted_options,
        "message": "\n".join(lines),
    }
    assert_zero_privacy_leakage(card)
    return card


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


def _in_sleep_hours(
    slot_start: datetime,
    slot_end: datetime,
    sleep_start_hour: int,
    sleep_end_hour: int,
) -> bool:
    if sleep_start_hour == sleep_end_hour:
        return False
    probe = slot_start
    while probe < slot_end:
        hour = probe.hour
        if sleep_start_hour > sleep_end_hour:
            if hour >= sleep_start_hour or hour < sleep_end_hour:
                return True
        else:
            if sleep_start_hour <= hour < sleep_end_hour:
                return True
        probe += timedelta(minutes=15)
    return False


def generate_anonymized_offers(
    *,
    busy_slots: list[CalendarBusySlot],
    duration_minutes: int,
    window_start: datetime,
    window_end: datetime,
    max_tier: int = 0,
    sleep_start_hour: int = 23,
    sleep_end_hour: int = 7,
    step_minutes: int = 30,
    max_offers: int = 16,
) -> list[AnonymizedSlotOffer]:
    """Build AnonymizedSlotOffer candidates up to ``max_tier`` without exposing any titles."""
    dur = timedelta(minutes=max(15, int(duration_minutes)))
    step = timedelta(minutes=max(15, int(step_minutes)))

    # Align cursor up to 15-min boundary
    cursor = window_start.replace(second=0, microsecond=0)
    rem = cursor.minute % 15
    if rem:
        cursor += timedelta(minutes=15 - rem)

    fixed_slots = [s for s in busy_slots if not s.movable]
    movable_slots = [s for s in busy_slots if s.movable]

    candidates: list[AnonymizedSlotOffer] = []
    while cursor + dur <= window_end:
        slot_end = cursor + dur
        if _in_sleep_hours(cursor, slot_end, sleep_start_hour, sleep_end_hour):
            cursor += step
            continue

        hits_fixed = any(_overlaps(cursor, slot_end, s.start_time, s.end_time) for s in fixed_slots)
        if hits_fixed:
            cursor += step
            continue

        hits_movable = any(_overlaps(cursor, slot_end, s.start_time, s.end_time) for s in movable_slots)
        if hits_movable:
            tier = 2
            score = 0.35
        else:
            start_h = cursor.hour + cursor.minute / 60.0
            end_h = slot_end.hour + slot_end.minute / 60.0
            if 9.0 <= start_h and end_h <= 18.0:
                tier = 0
                # Peak preference around 10:00 and 15:00
                dist = min(abs(start_h - 10.0), abs(start_h - 15.0))
                score = round(max(0.75, 0.98 - dist * 0.04), 4)
            else:
                tier = 1
                score = 0.62

        if tier <= max_tier:
            candidates.append(
                AnonymizedSlotOffer(
                    slot_id=f"slot_{uuid.uuid4().hex[:8]}",
                    start_time=cursor,
                    end_time=slot_end,
                    preference_score=score,
                    relaxation_tier=tier,
                )
            )
        cursor += step

    # Prefer lower tier first, then higher preference score, then earlier time
    candidates.sort(key=lambda o: (o.relaxation_tier, -o.preference_score, o.start_time))
    return candidates[:max_offers]


def intersect_slot_offers(
    local_offers: list[AnonymizedSlotOffer],
    peer_offers: list[AnonymizedSlotOffer],
    duration_minutes: int,
) -> list[AnonymizedSlotOffer]:
    """Find mutually agreeable intervals >= ``duration_minutes`` and rank Top-3."""
    dur = timedelta(minutes=max(15, int(duration_minutes)))
    merged: dict[tuple[datetime, datetime], AnonymizedSlotOffer] = {}

    for loc in local_offers:
        for peer in peer_offers:
            ov_start = max(loc.start_time, peer.start_time)
            ov_end = min(loc.end_time, peer.end_time)
            if ov_end - ov_start < dur:
                continue
            cand_end = ov_start + dur
            combined_score = round((float(loc.preference_score) + float(peer.preference_score)) / 2.0, 4)
            tier = max(int(loc.relaxation_tier), int(peer.relaxation_tier))
            key = (ov_start, cand_end)
            existing = merged.get(key)
            if existing is None or (tier, -combined_score) < (
                existing.relaxation_tier,
                -existing.preference_score,
            ):
                merged[key] = AnonymizedSlotOffer(
                    slot_id=f"agreed_{uuid.uuid4().hex[:8]}",
                    start_time=ov_start,
                    end_time=cand_end,
                    preference_score=combined_score,
                    relaxation_tier=tier,
                )

    ranked = sorted(
        merged.values(),
        key=lambda o: (o.relaxation_tier, -o.preference_score, o.start_time),
    )
    return ranked[:3]


async def _default_freebusy_provider(
    window_start: datetime,
    window_end: datetime,
) -> list[CalendarBusySlot]:
    """Lazily query calendar_manager.get_freebusy with safe fallback to local pending tasks."""
    try:
        from backend.calendars.manager import calendar_manager

        if hasattr(calendar_manager, "get_freebusy"):
            return await calendar_manager.get_freebusy(
                window_start,
                window_end,
                include_local=True,
            )
    except Exception as exc:
        logger.debug("calendar_manager.get_freebusy fallback in A2A: %s", exc)

    tasks = await repo.list_tasks(status="pending", task_type="schedule")
    slots: list[CalendarBusySlot] = []
    for task in tasks:
        t_start = as_naive_datetime(task.start_time)
        if t_start is None:
            continue
        t_end = as_naive_datetime(task.end_time) or (t_start + timedelta(minutes=30))
        if _overlaps(t_start, t_end, window_start, window_end):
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


FreebusyProvider = Callable[[datetime, datetime], Awaitable[list[CalendarBusySlot]]]


def _get_sleep_hours() -> tuple[int, int]:
    raw_start = config_manager.get("agent_sleep_start_hour", 23)
    raw_end = config_manager.get("agent_sleep_end_hour", 7)
    sleep_start = int(23 if raw_start is None or raw_start == "" else raw_start)
    sleep_end = int(7 if raw_end is None or raw_end == "" else raw_end)
    return max(0, min(23, sleep_start)), max(0, min(23, sleep_end))


class A2ANegotiatorService:
    """Stateful A2A Agent Card + JSON-RPC 2.0 blind negotiation handler."""

    def __init__(
        self,
        *,
        freebusy_provider: Optional[FreebusyProvider] = None,
        agent_name: Optional[str] = None,
        public_url: Optional[str] = None,
        timezone_name: Optional[str] = None,
        max_sessions: int = _MAX_NEGOTIATION_SESSIONS,
    ) -> None:
        self._freebusy_provider = freebusy_provider
        self._agent_name = agent_name
        self._public_url = public_url
        self._timezone_name = timezone_name
        self._max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[str, NegotiationSession] = OrderedDict()

    def _store_session(self, session: NegotiationSession) -> None:
        self._sessions[session.session_id] = session
        self._sessions.move_to_end(session.session_id)
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)

    def get_agent_card(self, base_url: Optional[str] = None) -> dict[str, Any]:
        name = self._agent_name or str(config_manager.get("a2a_agent_name", "Chrono Secretary") or "Chrono Secretary")
        url = self._public_url or base_url or str(
            config_manager.get("a2a_public_url", "http://localhost:8000") or "http://localhost:8000"
        )
        tz = self._timezone_name or str(config_manager.get("timezone", "Asia/Shanghai") or "Asia/Shanghai")
        return {
            "name": name,
            "description": "Privacy-preserving personal scheduling & blind slot negotiation agent",
            "url": url.rstrip("/"),
            "version": "2.0.0",
            "timezone": tz,
            "capabilities": {
                "streaming": False,
                "pushNotifications": False,
                "stateTransitionHistory": True,
                "blindNegotiation": True,
                "maxNegotiationRounds": MAX_NEGOTIATION_ROUNDS,
            },
            "skills": [
                {
                    "id": "blind_schedule_negotiation",
                    "name": "Privacy-Preserving Blind Schedule Negotiation",
                    "description": (
                        "Negotiates mutually free meeting slots via AnonymizedSlotOffer "
                        "without disclosing schedule titles or private descriptions."
                    ),
                    "tags": ["scheduling", "a2a", "privacy", "blind-negotiation"],
                }
            ],
            "defaultInputModes": ["application/json", "text/plain"],
            "defaultOutputModes": ["application/json"],
        }

    async def _load_busy_and_titles(
        self, window_start: datetime, window_end: datetime
    ) -> tuple[list[CalendarBusySlot], list[str]]:
        provider = self._freebusy_provider or _default_freebusy_provider
        slots = await provider(window_start, window_end)
        sensitive_titles = [s.title for s in slots if getattr(s, "title", None)]
        return slots, sensitive_titles

    @staticmethod
    def _parse_peer_offers(params: dict[str, Any]) -> list[AnonymizedSlotOffer]:
        raw_offers: list[Any] = []
        if isinstance(params.get("offers"), list):
            raw_offers.extend(params["offers"])
        msg = params.get("message")
        if isinstance(msg, dict):
            for part in msg.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("data"), dict):
                    part_offers = part["data"].get("offers")
                    if isinstance(part_offers, list):
                        raw_offers.extend(part_offers)
        parsed: list[AnonymizedSlotOffer] = []
        for item in raw_offers:
            if isinstance(item, AnonymizedSlotOffer):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(AnonymizedSlotOffer.model_validate(item))
        return parsed

    @staticmethod
    def _serialize_offer(offer: AnonymizedSlotOffer) -> dict[str, Any]:
        return {
            "slot_id": offer.slot_id,
            "start_time": datetime_to_iso(offer.start_time),
            "end_time": datetime_to_iso(offer.end_time),
            "preference_score": round(float(offer.preference_score), 4),
            "relaxation_tier": int(offer.relaxation_tier),
        }

    def _serialize_session_result(
        self,
        session: NegotiationSession,
        sensitive_titles: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": session.session_id,
            "status": {
                "state": session.state,
                "timestamp": datetime_to_iso(session.updated_at),
            },
            "round_num": session.round_num,
            "max_rounds": session.max_rounds,
            "state_history": list(session.state_history),
            "counter_offers": [self._serialize_offer(o) for o in session.local_offers],
            "top_slots": [self._serialize_offer(o) for o in session.top_slots],
            "agreed_slot": (
                self._serialize_offer(session.agreed_slot)
                if session.agreed_slot is not None
                else None
            ),
        }
        if session.fallback_card is not None:
            result["fallback_card"] = session.fallback_card
        assert_zero_privacy_leakage(result, forbidden_titles=sensitive_titles)
        return result

    async def handle_rpc(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rpc_id = body.get("id")
        if body.get("jsonrpc") != "2.0" or not isinstance(body.get("method"), str):
            return 400, {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }

        method = body["method"]
        params = body.get("params") or {}
        if not isinstance(params, dict):
            return 400, {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32602, "message": "Invalid params"},
            }

        if method == "tasks/send":
            return await self._handle_tasks_send(rpc_id, params)
        if method == "tasks/get":
            return self._handle_tasks_get(rpc_id, params)
        if method == "tasks/cancel":
            return self._handle_tasks_cancel(rpc_id, params)

        return 404, {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def _handle_tasks_send(
        self, rpc_id: Any, params: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        session_id = str(params.get("id") or f"a2a_{uuid.uuid4().hex[:12]}")
        session = self._sessions.get(session_id)

        if session is None:
            w_start = as_naive_datetime(params.get("window_start"))
            w_end = as_naive_datetime(params.get("window_end"))
            if w_start is None or w_end is None or w_end <= w_start:
                return 200, {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "id": session_id,
                        "status": {"state": "failed"},
                        "state_history": ["submitted", "failed"],
                        "error": "window_start and window_end must define a valid interval",
                    },
                }
            duration = max(15, int(params.get("duration_minutes") or 60))
            max_rounds = max(1, min(MAX_NEGOTIATION_ROUNDS, int(params.get("max_rounds") or MAX_NEGOTIATION_ROUNDS)))
            session = NegotiationSession(
                session_id=session_id,
                state="submitted",
                round_num=0,
                max_rounds=max_rounds,
                duration_minutes=duration,
                window_start=w_start,
                window_end=w_end,
                state_history=["submitted"],
            )
            self._store_session(session)
        else:
            self._sessions.move_to_end(session_id)

        if session.state in ("completed", "canceled"):
            return 200, {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": self._serialize_session_result(session),
            }

        session.state = "working"
        if session.state_history[-1] != "working":
            session.state_history.append("working")

        requested_round = int(params.get("round_num") or (session.round_num + 1))
        session.round_num = min(session.max_rounds, max(session.round_num + 1, requested_round))

        peer_offers = self._parse_peer_offers(params)
        if peer_offers:
            session.peer_offers = peer_offers

        busy_slots, sensitive_titles = await self._load_busy_and_titles(
            session.window_start, session.window_end
        )
        sleep_start, sleep_end = _get_sleep_hours()
        max_tier = min(2, max(0, session.round_num - 1))

        session.local_offers = generate_anonymized_offers(
            busy_slots=busy_slots,
            duration_minutes=session.duration_minutes,
            window_start=session.window_start,
            window_end=session.window_end,
            max_tier=max_tier,
            sleep_start_hour=sleep_start,
            sleep_end_hour=sleep_end,
        )

        top_slots = intersect_slot_offers(
            session.local_offers,
            session.peer_offers,
            session.duration_minutes,
        )
        session.updated_at = datetime.now()

        if top_slots:
            session.top_slots = top_slots
            session.agreed_slot = top_slots[0]
            session.state = "completed"
            session.state_history.append("completed")
        else:
            session.state = "input-required"
            if session.state_history[-1] != "input-required":
                session.state_history.append("input-required")
            if session.round_num >= session.max_rounds:
                session.fallback_card = generate_human_fallback_card(
                    duration_minutes=session.duration_minutes,
                    window_start=session.window_start,
                    window_end=session.window_end,
                    candidate_slots=session.local_offers,
                )

        result = self._serialize_session_result(session, sensitive_titles=sensitive_titles)
        return 200, {"jsonrpc": "2.0", "id": rpc_id, "result": result}

    def _handle_tasks_get(self, rpc_id: Any, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session_id = str(params.get("id") or "")
        session = self._sessions.get(session_id)
        if session is None:
            return 404, {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32001, "message": f"Task not found: {session_id}"},
            }
        return 200, {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": self._serialize_session_result(session),
        }

    def _handle_tasks_cancel(self, rpc_id: Any, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session_id = str(params.get("id") or "")
        session = self._sessions.get(session_id)
        if session is None:
            return 404, {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32001, "message": f"Task not found: {session_id}"},
            }
        session.state = "canceled"
        session.state_history.append("canceled")
        session.updated_at = datetime.now()
        return 200, {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": self._serialize_session_result(session),
        }


def create_a2a_router(service: Optional[A2ANegotiatorService] = None) -> APIRouter:
    """Create a FastAPI APIRouter exposing A2A Agent Card and JSON-RPC 2.0 endpoints."""
    svc = service or negotiator
    router = APIRouter(tags=["A2A Protocol"])

    @router.get("/.well-known/agent.json")
    async def get_agent_card(request: Request) -> JSONResponse:
        base_url = str(request.base_url).rstrip("/")
        return JSONResponse(svc.get_agent_card(base_url=base_url))

    @router.post("/a2a/rpc")
    async def post_a2a_rpc(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                },
            )
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                },
            )
        status_code, payload = await svc.handle_rpc(body)
        return JSONResponse(status_code=status_code, content=payload)

    return router


negotiator = A2ANegotiatorService()
a2a_router = create_a2a_router(negotiator)


async def initiate_negotiation(
    peer_url: str,
    duration_minutes: int,
    window_start: datetime,
    window_end: datetime,
    *,
    max_rounds: int = MAX_NEGOTIATION_ROUNDS,
    local_busy_slots: Optional[list[CalendarBusySlot]] = None,
    forbidden_titles: Optional[list[str]] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Client helper executing bounded-round blind slot negotiation with a peer A2A agent."""
    base_url = peer_url.rstrip("/")
    bounded_rounds = max(1, min(MAX_NEGOTIATION_ROUNDS, int(max_rounds or MAX_NEGOTIATION_ROUNDS)))
    w_start = as_naive_datetime(window_start)
    w_end = as_naive_datetime(window_end)
    if w_start is None or w_end is None or w_end <= w_start:
        raise ValueError("Invalid negotiation window")

    if local_busy_slots is None:
        busy_slots = await _default_freebusy_provider(w_start, w_end)
    else:
        busy_slots = list(local_busy_slots)

    sensitive_titles = list(forbidden_titles or [])
    for slot in busy_slots:
        if getattr(slot, "title", None):
            sensitive_titles.append(slot.title)

    sleep_start, sleep_end = _get_sleep_hours()

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=20.0)
    session_id = f"a2a_{uuid.uuid4().hex[:12]}"
    last_local_offers: list[AnonymizedSlotOffer] = []
    last_result: dict[str, Any] = {}
    peer_card: dict[str, Any] = {}

    try:
        card_resp = await client.get(f"{base_url}/.well-known/agent.json")
        card_resp.raise_for_status()
        peer_card = card_resp.json()

        for round_num in range(1, bounded_rounds + 1):
            max_tier = min(2, round_num - 1)
            local_offers = generate_anonymized_offers(
                busy_slots=busy_slots,
                duration_minutes=duration_minutes,
                window_start=w_start,
                window_end=w_end,
                max_tier=max_tier,
                sleep_start_hour=sleep_start,
                sleep_end_hour=sleep_end,
            )
            last_local_offers = local_offers

            rpc_payload = {
                "jsonrpc": "2.0",
                "id": f"req_{round_num}_{uuid.uuid4().hex[:6]}",
                "method": "tasks/send",
                "params": {
                    "id": session_id,
                    "round_num": round_num,
                    "max_rounds": bounded_rounds,
                    "duration_minutes": int(duration_minutes),
                    "window_start": datetime_to_iso(w_start),
                    "window_end": datetime_to_iso(w_end),
                    "offers": [
                        A2ANegotiatorService._serialize_offer(o) for o in local_offers
                    ],
                },
            }
            assert_zero_privacy_leakage(rpc_payload, forbidden_titles=sensitive_titles)

            rpc_resp = await client.post(f"{base_url}/a2a/rpc", json=rpc_payload)
            rpc_resp.raise_for_status()
            body = rpc_resp.json()
            assert_zero_privacy_leakage(body, forbidden_titles=sensitive_titles)

            last_result = body.get("result") or {}
            state = (last_result.get("status") or {}).get("state")
            if state == "completed":
                return {
                    "ok": True,
                    "status": "completed",
                    "session_id": session_id,
                    "rounds_used": round_num,
                    "agreed_slot": last_result.get("agreed_slot"),
                    "top_slots": last_result.get("top_slots") or [],
                    "state_history": last_result.get("state_history") or [],
                    "peer_card": peer_card,
                }
            if state == "failed":
                return {
                    "ok": False,
                    "status": "failed",
                    "session_id": session_id,
                    "rounds_used": round_num,
                    "agreed_slot": None,
                    "top_slots": [],
                    "state_history": last_result.get("state_history") or [],
                    "peer_card": peer_card,
                    "error": last_result.get("error"),
                }

        fallback_card = last_result.get("fallback_card") or generate_human_fallback_card(
            duration_minutes=duration_minutes,
            window_start=w_start,
            window_end=w_end,
            candidate_slots=last_local_offers,
        )
        return {
            "ok": False,
            "status": "input-required",
            "session_id": session_id,
            "rounds_used": bounded_rounds,
            "agreed_slot": None,
            "top_slots": [],
            "fallback_card": fallback_card,
            "state_history": last_result.get("state_history") or [],
            "peer_card": peer_card,
        }
    finally:
        if owns_client:
            await client.aclose()


__all__ = [
    "A2ANegotiatorService",
    "FORBIDDEN_PRIVACY_KEYS",
    "MAX_NEGOTIATION_ROUNDS",
    "NegotiationSession",
    "PrivacyLeakageError",
    "a2a_router",
    "assert_zero_privacy_leakage",
    "create_a2a_router",
    "generate_anonymized_offers",
    "generate_human_fallback_card",
    "initiate_negotiation",
    "intersect_slot_offers",
    "negotiator",
]
