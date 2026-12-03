"""Fast/Slow Dual-Path Router with conservative whitelist and HITL resume detection."""
from __future__ import annotations

from datetime import datetime, timedelta
import logging
import re
import time
from typing import Any, Optional
import unicodedata
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from backend.agent.guardrails import detect_injection_flags
from backend.calendars.manager import calendar_manager
from backend.core.config_manager import config_manager
from backend.core.database import as_naive_datetime
from backend.core.nlu_engine import NLUEngine
from backend.core.repository import repo
from backend.core.schemas import IntentType, NLUResult, RoutingPath, UnifiedIncomingMessage

logger = logging.getLogger(__name__)

# Recurrence suffixes supported deterministically by nlu_engine._extract_rrule_and_clean_title
_RECURRENCE_SUFFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[，,\s]*(?:并且|并)?(?:每天|每日)(?:都)?(?:重复)?(?:提醒)?$"),
    re.compile(r"[，,\s]*(?:并且|并)?每周(?:都)?(?:重复)?(?:提醒)?$"),
    re.compile(r"[，,\s]*(?:并且|并)?每月(?:都)?(?:重复)?(?:提醒)?$"),
    re.compile(r"[，,\s]*(?:并且|并)?(?:每个)?工作日(?:都)?(?:重复)?(?:提醒)?$"),
    re.compile(r"[，,\s]*(?:并且|并)?重复提醒(?:我)?$"),
)

# HITL natural-language replies (confirm / select option / cancel / tweak)
_HITL_CONFIRM_OR_REPLY_RE = re.compile(
    r"^(?:确认|同意|好的|好|可以|没问题|就这样|确定|保存|执行|行|ok|yes|y|"
    r"选方案\s*\d+|方案\s*\d+|选\s*\d+|[123]|"
    r"取消|放弃|算了|别排了?|不要了?|拒绝|no|cancel)|"
    r"(?:选方案\s*\d+|方案\s*\d+|别排|不要排|改到|换成|换到|压缩|延长|推迟到)",
    re.IGNORECASE,
)
_NEW_TASK_EXPLICIT_RE = re.compile(
    r"(?:提醒我|帮我记|新建|作答时间|最晚.*截止|DDL\s*[:：])",
    re.IGNORECASE,
)

# Untrusted external text / notice extraction cues (never triggered on simple 课堂练习 cards)
_UNTRUSTED_SOURCE_RE = re.compile(
    r"<\s*/?\s*untrusted_external_data\b|"
    r"(?:^|\n)\s*(?:From|Subject|发件人|收件人|主题)\s*[:：]|"
    r"(?:提取|抽取|整理).{0,10}(?:邮件|通知|正文|附件|公告)|"
    r"(?:以下|这封)(?:是)?(?:邮件|转发|外部通知)",
    re.IGNORECASE,
)

# Complex planning / multi-task / MCP / A2A triggers -> Slow Path
_COMPLEX_PLANNING_RE = re.compile(
    r"并且|顺便|以及|还要|另外|同时|然后|如果.{1,20}就|"
    r"帮我排|帮我安排|安排一下|帮我规划|怎么排|拆成|拆分|分解|"
    r"空不空|有空吗|有没有空|冲突|腾出|重排|权衡|过载|"
    r"约.{1,12}开会|协商|A2A|通勤|路程|天气",
    re.IGNORECASE,
)
_MULTI_CLAUSE_RE = re.compile(r"[;；]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")


def _normalize_security_text(text: str) -> str:
    """Normalize fullwidth/compatibility Unicode and strip invisible zero-width chars."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    return _ZERO_WIDTH_RE.sub("", nfkc)


def _strip_recurrence_suffix(text: str) -> str:
    cleaned = (text or "").strip(" ，。！？!?")
    for pat in _RECURRENCE_SUFFIX_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub("", cleaned).strip(" ，。！？!?")
            break
    return cleaned


class _DeterministicOnlyNLU(NLUEngine):
    """Dedicated NLUEngine clone whose _parse_llm never triggers network/LLM calls."""

    def __init__(self) -> None:
        super().__init__()
        self.fell_through_to_llm = False

    async def parse(
        self,
        text: str,
        has_reply: bool = False,
        reference_time: datetime | None = None,
    ) -> NLUResult:
        self.fell_through_to_llm = False
        return await super().parse(text, has_reply=has_reply, reference_time=reference_time)

    async def _parse_llm(
        self,
        text: str,
        has_reply: bool,
        *,
        now: datetime | None = None,
        reference_time: datetime | None = None,
    ) -> NLUResult:
        self.fell_through_to_llm = True
        return NLUResult(intent=IntentType.UNKNOWN)


class RouteDecision(BaseModel):
    path: RoutingPath
    reason: str
    thread_id: Optional[str] = None
    resume_hitl: bool = False
    untrusted_flags: list[str] = Field(default_factory=list)
    nlu_preview: Optional[NLUResult] = None
    latency_ms: float = 0.0


class DualPathRouter:
    """Routes simple deterministic commands to Fast Path (<20ms, 0 tokens) and complex/risky inputs to Slow Path."""

    def __init__(self) -> None:
        self._nlu_no_llm = _DeterministicOnlyNLU()

    @staticmethod
    def _local(value: datetime) -> datetime:
        tz = ZoneInfo(config_manager.get("timezone", "Asia/Shanghai"))
        return value.replace(tzinfo=tz) if value.tzinfo is None else value.astimezone(tz)

    @staticmethod
    def _local_naive(value: datetime) -> datetime:
        dt = DualPathRouter._local(value)
        return dt.replace(tzinfo=None, microsecond=0)

    @staticmethod
    def _has_complex_signals(stripped_text: str) -> bool:
        if not stripped_text:
            return False
        if _COMPLEX_PLANNING_RE.search(stripped_text):
            return True
        if _MULTI_CLAUSE_RE.search(stripped_text):
            parts = [p.strip() for p in _MULTI_CLAUSE_RE.split(stripped_text) if p.strip()]
            if len(parts) >= 2:
                return True
        return False

    @staticmethod
    def _looks_like_hitl_reply(text: str) -> bool:
        cleaned = (text or "").strip(" ，。！？!?")
        if not cleaned:
            return False
        if _NEW_TASK_EXPLICIT_RE.search(cleaned):
            return False
        return bool(_HITL_CONFIRM_OR_REPLY_RE.search(cleaned))

    async def _has_local_schedule_conflict(
        self, start_dt: datetime, end_dt: Optional[datetime]
    ) -> bool:
        win_start = self._local_naive(start_dt)
        win_end = (
            self._local_naive(end_dt)
            if end_dt is not None
            else (win_start + timedelta(minutes=30))
        )
        if win_end <= win_start:
            win_end = win_start + timedelta(minutes=30)

        try:
            busy_slots = await calendar_manager.get_freebusy(
                win_start, win_end, include_local=True
            )
        except Exception as exc:
            logger.debug("Router local freebusy check skipped (%s): %s", type(exc).__name__, exc)
            return False

        for slot in busy_slots:
            if (slot.status or "").lower() == "cancelled":
                continue
            s_start = as_naive_datetime(slot.start_time)
            s_end = as_naive_datetime(slot.end_time)
            if s_start is None or s_end is None:
                continue
            if s_start < win_end and s_end > win_start:
                return True
        return False

    async def route(self, msg: UnifiedIncomingMessage) -> RouteDecision:
        started = time.perf_counter()

        def _finish(
            path: RoutingPath,
            reason: str,
            *,
            thread_id: Optional[str] = None,
            resume_hitl: bool = False,
            untrusted_flags: Optional[list[str]] = None,
            nlu_preview: Optional[NLUResult] = None,
        ) -> RouteDecision:
            elapsed = round((time.perf_counter() - started) * 1000.0, 3)
            return RouteDecision(
                path=path,
                reason=reason,
                thread_id=thread_id,
                resume_hitl=resume_hitl,
                untrusted_flags=list(untrusted_flags or []),
                nlu_preview=nlu_preview,
                latency_ms=elapsed,
            )

        text = (msg.text or "").strip()
        channel_val = msg.channel.value

        # 1. Check HITL resume FIRST (quote reply or active waiting session response)
        if msg.reply_to_msg_id:
            try:
                binding = await repo.get_hitl_binding_by_msg_id(
                    channel_val, msg.reply_to_msg_id
                )
                if binding is not None and binding.status == "waiting":
                    return _finish(
                        RoutingPath.SLOW,
                        "resume_hitl",
                        thread_id=binding.thread_id,
                        resume_hitl=True,
                    )
            except Exception as exc:
                logger.debug("HITL binding lookup by msg_id failed: %s", exc)
        else:
            if self._looks_like_hitl_reply(text):
                try:
                    active = await repo.get_active_hitl_binding(channel_val, msg.sender_id)
                    if active is not None and active.status == "waiting":
                        return _finish(
                            RoutingPath.SLOW,
                            "resume_hitl",
                            thread_id=active.thread_id,
                            resume_hitl=True,
                        )
                except Exception as exc:
                    logger.debug("Active HITL binding lookup failed: %s", exc)

        # 2. Untrusted external text & prompt injection detection
        normalized_sec = _normalize_security_text(text)
        injection_flags = detect_injection_flags(text)
        if not injection_flags and normalized_sec != text:
            injection_flags = detect_injection_flags(normalized_sec)
        if (
            injection_flags
            or _UNTRUSTED_SOURCE_RE.search(text)
            or _UNTRUSTED_SOURCE_RE.search(normalized_sec)
        ):
            return _finish(
                RoutingPath.SLOW,
                "untrusted_or_injection",
                untrusted_flags=injection_flags,
            )

        # 3. Deterministic L0/L1 check BEFORE generic "并且" multi-task detection
        if msg.reply_to_msg_id:
            try:
                quoted_task = await repo.get_task_by_msg_id(
                    channel_val, msg.reply_to_msg_id
                )
            except Exception:
                quoted_task = None

            if quoted_task is None:
                # Let existing _process return the exact "未找到这条引用对应的任务..." message
                return _finish(RoutingPath.FAST, "reply_task_not_found")

            ref = quoted_task.deadline or quoted_task.start_time
            nlu_res = await self._nlu_no_llm.parse(
                text,
                has_reply=True,
                reference_time=self._local(ref) if ref else None,
            )
            stripped = _strip_recurrence_suffix(text)
            if (
                not self._nlu_no_llm.fell_through_to_llm
                and not self._has_complex_signals(stripped)
                and (
                    nlu_res.intent
                    in (
                        IntentType.COMPLETE_TASK,
                        IntentType.CANCEL_TASK,
                        IntentType.MODIFY_TASK,
                    )
                    or bool(nlu_res.clarification)
                )
            ):
                return _finish(
                    RoutingPath.FAST,
                    f"fast_reply_{nlu_res.intent.value}",
                    nlu_preview=nlu_res,
                )
            return _finish(
                RoutingPath.SLOW,
                "complex_quote_reply",
                nlu_preview=nlu_res,
            )

        # Non-reply deterministic L0/L1 pre-check
        nlu_res = await self._nlu_no_llm.parse(text, has_reply=False)
        stripped = _strip_recurrence_suffix(text)
        has_complex = self._has_complex_signals(stripped)

        if not self._nlu_no_llm.fell_through_to_llm and not has_complex:
            if nlu_res.intent in (
                IntentType.QUERY_PENDING,
                IntentType.COMPLETE_TASK,
                IntentType.CANCEL_TASK,
                IntentType.MODIFY_TASK,
                IntentType.CREATE_MEMO_DDL,
            ):
                return _finish(
                    RoutingPath.FAST,
                    f"fast_{nlu_res.intent.value}",
                    nlu_preview=nlu_res,
                )

            if nlu_res.intent == IntentType.CREATE_SCHEDULE:
                if nlu_res.start_time is not None:
                    has_conflict = await self._has_local_schedule_conflict(
                        nlu_res.start_time, nlu_res.end_time
                    )
                    if has_conflict:
                        return _finish(
                            RoutingPath.SLOW,
                            "schedule_conflict",
                            nlu_preview=nlu_res,
                        )
                return _finish(
                    RoutingPath.FAST,
                    "fast_create_schedule",
                    nlu_preview=nlu_res,
                )

            if nlu_res.clarification:
                return _finish(
                    RoutingPath.FAST,
                    "fast_clarification",
                    nlu_preview=nlu_res,
                )

        # 4. Conservative fallback to Slow Path (LangGraph + CP-SAT + Memory + HITL)
        slow_reason = "complex_planning" if has_complex else "slow_agent_reasoning"
        return _finish(RoutingPath.SLOW, slow_reason, nlu_preview=nlu_res)


dual_router = DualPathRouter()

__all__ = ["DualPathRouter", "RouteDecision", "dual_router"]
