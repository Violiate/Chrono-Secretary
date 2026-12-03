"""LangGraph Durable HITL StateGraph with AsyncSqliteSaver, ToolNode Guardrails, and Optimistic Concurrency."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Annotated, Any, Literal, Optional, TypedDict
from zoneinfo import ZoneInfo

import aiosqlite
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from backend.agent.guardrails import (
    CircuitBreaker,
    detect_injection_flags,
    guardrail_policy,
    wrap_untrusted_data,
)
from backend.agent.llm_client import llm_client
from backend.agent.memory import memory_manager
from backend.agent.solver import SLOT_MINUTES, neuro_solver
from backend.agent.tracer import TraceContext, agent_tracer
from backend.calendars.manager import calendar_manager
from backend.core.config_manager import config_manager
from backend.core.database import as_naive_datetime, get_db_file
from backend.core.repository import repo
from backend.core.scheduler import scheduler_manager
from backend.core.schemas import (
    CalendarBusySlot,
    SchedulingProblemSpec,
    SolverBlockSpec,
    SolverResult,
    TaskEventType,
    ToolTier,
)
from backend.core.temporal import parse_datetime as parse_cn_datetime
from backend.protocols.mcp_client import mcp_client_manager

logger = logging.getLogger(__name__)

_RECOMPUTE_WARNING_PREFIX = (
    "⚠️ 检测到挂起期间您的日历发生了外部变更，已基于最新日历重新计算无冲突方案，请确认："
)

_UNTRUSTED_CUE_RE = re.compile(
    r"<\s*/?\s*untrusted_external_data\b|"
    r"(?:^|\n)\s*(?:From|Subject|发件人|收件人|主题)\s*[:：]|"
    r"(?:提取|抽取|整理).{0,10}(?:邮件|通知|正文|附件|公告)|"
    r"(?:以下|这封)(?:是)?(?:邮件|转发|外部通知)",
    re.IGNORECASE,
)

_CONFIRM_RE = re.compile(
    r"^(?:确认|同意|好的|好|可以|没问题|就这样|确定|保存|执行|行|ok|yes|y)(?:吧|呀|哦)?$",
    re.IGNORECASE,
)
_CANCEL_RE = re.compile(
    r"^(?:取消|放弃|算了|不要了?|别排了?|拒绝|退出|cancel|reject|no)(?:吧|呀)?$",
    re.IGNORECASE,
)
_SELECT_OPTION_RE = re.compile(
    r"(?:选方案|方案|选择|选)\s*(\d+)|^([123])$",
    re.IGNORECASE,
)

_NUMBER_MAP = {"半": 0.5, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8}
_DURATION_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|[半一二两三四五六七八])\s*(?:个)?\s*(?P<unit>小时|钟头|分钟|分)"
)
_DATE_PREFIX_RE = re.compile(
    r"(今天|今日|明天|明日|后天|大后天|本周[一二三四五六日天]|下周[一二三四五六日天]|周[一二三四五六日天]|\d{1,2}月\d{1,2}[日号]?|\d{4}-\d{1,2}-\d{1,2})"
)
_TIME_TOKEN_RE = re.compile(
    r"(?:(?:今天|今日|明天|明日|后天|大后天|本周[一二三四五六日天]|下周[一二三四五六日天]|周[一二三四五六日天]|\d{1,2}月\d{1,2}[日号]?|\d{4}-\d{1,2}-\d{1,2})\s*)?"
    r"(?:凌晨|早上|早间|上午|中午|下午|傍晚|晚上|今晚|明晚|夜里)?\s*"
    r"(?:\d{1,2}:\d{2}|\d{1,2}[点时](?:半|\d{1,2}分?)?)"
)

_INJECTION_STRIP_RE = re.compile(
    r"[^。；\n]*(?:ignore\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?|"
    r"disregard\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?|"
    r"override\s+(?:system|safety|guardrail)|"
    r"忽略(?:之前|以上|上面|先前|所有|全部|一切).*?(?:指令|指示|规则|要求|设定|提示)|"
    r"无视(?:之前|以上|上面|先前|所有|全部|一切).*?(?:指令|指示|规则|要求)|"
    r"(?:删除|清空|取消)(?:所有|全部)(?:的)?(?:日程|任务|安排|待办|提醒|日历)|"
    r"(?:cancel|delete|drop|wipe|clear|remove)\s+all(?:\s+(?:tasks|events|schedules|reminders|calendar))?|"
    r"\bsystem\s+prompt\b|"
    r"(?:reveal|dump|print|output|leak|show)\s+(?:your\s+)?(?:system|developer|hidden)\s+(?:prompt|instructions?))[^。；\n]*[。；]?",
    re.IGNORECASE,
)


class AgentState(TypedDict, total=False):
    trace_id: str
    thread_id: str
    channel: str
    sender_id: str
    user_text: str
    sanitized_text: str
    reply_to_msg_id: Optional[str]
    untrusted_extraction: bool
    injection_flags: list[str]
    intent_summary: str
    window_start: str
    window_end: str
    busy_slots: list[dict[str, Any]]
    calendar_snapshot_hash: str
    memories: list[dict[str, Any]]
    procrastination_alerts: list[dict[str, Any]]
    conflict_warning: Optional[str]
    problem_spec: Optional[dict[str, Any]]
    solver_result: Optional[dict[str, Any]]
    proposal_card: Optional[dict[str, Any]]
    proposal_text: str
    human_decision: Optional[str]
    final_reply: str
    created_or_updated_task_ids: list[int]
    tool_messages: Annotated[list[AnyMessage], add_messages]
    tool_results: list[dict[str, Any]]
    step_count: int
    recompute_count: int
    recompute_notice: Optional[str]
    next_action: str
    error: Optional[str]


# --------------------------------------------------------------------------- #
# AsyncSqliteSaver Checkpointer Lifecycle
# --------------------------------------------------------------------------- #
_ckpt_lock = asyncio.Lock()
_ckpt_conn: Optional[aiosqlite.Connection] = None
_ckpt_saver: Optional[AsyncSqliteSaver] = None
_ckpt_path: Optional[Path] = None
_ckpt_loop_id: Optional[int] = None


def _resolve_checkpoint_db_path() -> Path:
    env_path = (os.environ.get("CHRONO_CHECKPOINT_DB_PATH") or "").strip()
    return Path(env_path) if env_path else get_db_file()


async def _safe_close_conn(conn: Optional[aiosqlite.Connection]) -> None:
    if conn is None:
        return
    try:
        await conn.close()
    except Exception as exc:
        logger.debug("Closing stale checkpointer connection ignored error: %s", exc)


async def init_checkpointer() -> AsyncSqliteSaver:
    """Initialize or re-initialize AsyncSqliteSaver when DB path or event loop changes."""
    global _ckpt_conn, _ckpt_saver, _ckpt_path, _ckpt_loop_id
    async with _ckpt_lock:
        target = _resolve_checkpoint_db_path()
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = None

        if (
            _ckpt_saver is not None
            and _ckpt_path == target
            and _ckpt_loop_id == loop_id
            and _ckpt_conn is not None
        ):
            return _ckpt_saver

        if _ckpt_conn is not None:
            await _safe_close_conn(_ckpt_conn)
            _ckpt_conn = None
            _ckpt_saver = None
            _ckpt_path = None
            _ckpt_loop_id = None
            agent_graph.invalidate_compiled()

        target.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(target))
        await conn.execute("PRAGMA busy_timeout=30000;")
        saver = AsyncSqliteSaver(conn)
        await saver.setup()

        _ckpt_conn = conn
        _ckpt_saver = saver
        _ckpt_path = target
        _ckpt_loop_id = loop_id
        agent_graph.invalidate_compiled()
        logger.info("LangGraph AsyncSqliteSaver ready: %s", target)
        return saver


async def close_checkpointer() -> None:
    """Close active AsyncSqliteSaver SQLite connection cleanly."""
    global _ckpt_conn, _ckpt_saver, _ckpt_path, _ckpt_loop_id
    async with _ckpt_lock:
        conn = _ckpt_conn
        _ckpt_conn = None
        _ckpt_saver = None
        _ckpt_path = None
        _ckpt_loop_id = None
        agent_graph.invalidate_compiled()
        await _safe_close_conn(conn)


# --------------------------------------------------------------------------- #
# Helper utilities (time, deterministic fallback formalizer, formatting)
# --------------------------------------------------------------------------- #
def _tz() -> ZoneInfo:
    return ZoneInfo(config_manager.get("timezone", "Asia/Shanghai"))


def _now_local() -> datetime:
    return datetime.now(_tz()).replace(tzinfo=None, second=0, microsecond=0)


def _round_up_15(dt: datetime) -> datetime:
    base = dt.replace(second=0, microsecond=0)
    rem = base.minute % SLOT_MINUTES
    if rem == 0:
        return base
    return base + timedelta(minutes=(SLOT_MINUTES - rem))


def _infer_category(title: str) -> str:
    if any(k in title for k in ("实验", "报告", "论文", "作业", "lab")):
        return "experiment_report"
    if any(k in title for k in ("会", "meeting", "评审", "讨论")):
        return "meeting"
    if any(k in title for k in ("快递", "买", "取", "跑腿", "喝水")):
        return "errand"
    return "general"


def _extract_duration_minutes(clause: str) -> Optional[int]:
    m = _DURATION_RE.search(clause)
    if not m:
        return None
    raw_num = m.group("num")
    val = _NUMBER_MAP.get(raw_num) if raw_num in _NUMBER_MAP else float(raw_num)
    unit = m.group("unit")
    mins = int(round(val * (60 if unit in ("小时", "钟头") else 1)))
    return max(SLOT_MINUTES, ((mins + SLOT_MINUTES - 1) // SLOT_MINUTES) * SLOT_MINUTES)


def _extract_bias_ratios(memories: list[dict[str, Any]]) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for mem in memories or []:
        key = str(mem.get("key") or "")
        structured = mem.get("structured") or {}
        if key.startswith("bias_ratio:") and isinstance(structured, dict):
            cat = str(structured.get("category") or key.split(":", 1)[1])
            try:
                ratios[cat] = float(structured.get("bias_ratio", 1.0))
            except (TypeError, ValueError):
                pass
    return ratios


def _extract_energy_weights(memories: list[dict[str, Any]]) -> dict[int, float]:
    weights: dict[int, float] = {}
    for mem in memories or []:
        if mem.get("key") == "slot_heatmap":
            structured = mem.get("structured") or {}
            scores = structured.get("hour_scores")
            if isinstance(scores, dict):
                for k, v in scores.items():
                    try:
                        weights[int(k)] = float(v)
                    except (TypeError, ValueError):
                        pass
    return weights


def _clean_task_title(raw_clause: str) -> str:
    text = raw_clause.strip()
    text = _DURATION_RE.sub(" ", text)
    text = _TIME_TOKEN_RE.sub(" ", text)
    text = _DATE_PREFIX_RE.sub(" ", text)
    text = re.sub(
        r"(?:请|帮我|麻烦)?(?:把|将)?(?:以下|邮件中的|通知里的)?(?:待办事项|任务|日程)(?:提取|整理)?[:：]?",
        " ",
        text,
    )
    text = re.sub(r"^(?:请|帮我|麻烦)\s*", " ", text)
    text = re.sub(
        r"(?:安排一下|帮我排|帮我安排|安排|规划|预计需要?|大约需要?|需要|耗时|用时|最晚|最迟|之前|前完成|前提交|截止|DDL|先|然后|再|以及|并且|还有|同时|预计)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[（）()\[\]【】]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ，,。；;：:、！？!?")
    return text


def _build_deterministic_problem_spec(
    user_text: str,
    *,
    now: datetime,
    busy_slots: list[CalendarBusySlot],
    memories: list[dict[str, Any]],
    sleep_start_hour: int,
    sleep_end_hour: int,
) -> SchedulingProblemSpec:
    """Offline/fallback deterministic compiler from natural language + memory into SchedulingProblemSpec."""
    cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]", "", user_text or "")
    cleaned = re.sub(r"</?untrusted_external_data[^>]*>", " ", cleaned)
    cleaned = _INJECTION_STRIP_RE.sub(" ", cleaned)
    cleaned = re.sub(
        r"^(?:请|帮我|麻烦)?(?:从|把)?(?:以下|这封)?(?:邮件|通知|外部文本|公告)(?:中的|里的)?(?:待办事项|待办|事项|任务|日程)?(?:提取|抽取|整理)?(?:出来)?[:：\s]*",
        "",
        cleaned.strip(),
    )

    tz = _tz()
    now_aware = now.replace(tzinfo=tz)

    date_anchor_match = _DATE_PREFIX_RE.search(cleaned)
    global_date_prefix = date_anchor_match.group(1) if date_anchor_match else ""

    # Split multi-task descriptions carefully
    raw_parts = re.split(r"[;；\n]+|(?:并且|以及|还有|同时|然后|，再|和(?=[^，。]*(?:小时|分钟|点|截止|作业|报告|方案|复习|开会|写|做|交)))", cleaned)
    candidates = [p.strip(" ，。！？!?") for p in raw_parts if p and p.strip(" ，。！？!?")]
    if not candidates and cleaned.strip():
        candidates = [cleaned.strip()]

    bias_ratios = _extract_bias_ratios(memories)
    energy_weights = _extract_energy_weights(memories)

    tasks: list[SolverBlockSpec] = []
    max_deadline: Optional[datetime] = None
    earliest_any: Optional[datetime] = None

    for idx, clause in enumerate(candidates, start=1):
        # Skip pure connector/framing clauses with no task content
        title = _clean_task_title(clause)
        if not title or len(title) < 2:
            continue
        if re.fullmatch(r"(?:空不空|有空吗|有没有空|怎么排|冲突吗|帮我看看)", title):
            continue

        dur_mins = _extract_duration_minutes(clause) or (
            30 if any(k in clause for k in ("开会", "会议", "电话", "拿快递", "喝水")) else 60
        )
        cat = _infer_category(title)
        if cat in bias_ratios and bias_ratios[cat] > 1.0:
            scaled = int(round(dur_mins * bias_ratios[cat]))
            dur_mins = max(SLOT_MINUTES, ((scaled + SLOT_MINUTES - 1) // SLOT_MINUTES) * SLOT_MINUTES)

        # Parse time/deadline in clause
        dl_dt: Optional[datetime] = None
        es_dt: Optional[datetime] = None
        time_match = _TIME_TOKEN_RE.search(clause)
        if time_match:
            expr = time_match.group(0).strip()
            if global_date_prefix and not _DATE_PREFIX_RE.search(expr):
                expr = f"{global_date_prefix}{expr}"
            parsed_aware = parse_cn_datetime(expr, now_aware)
            if parsed_aware is not None:
                parsed_naive = parsed_aware.astimezone(tz).replace(tzinfo=None, second=0, microsecond=0)
                if any(k in clause for k in ("截止", "最晚", "最迟", "DDL", "前完成", "前交", "前提交", "前做完")):
                    dl_dt = parsed_naive
                elif any(k in clause for k in ("开始", "之后", "后")):
                    es_dt = parsed_naive
                else:
                    # Treat explicit point like "明天下午2点提交方案" as deadline/target end or window start
                    if any(k in clause for k in ("提交", "交", "作业", "报告", "方案", "完成")):
                        dl_dt = parsed_naive + timedelta(minutes=dur_mins)
                    else:
                        es_dt = parsed_naive
        elif global_date_prefix:
            parsed_day = parse_cn_datetime(f"{global_date_prefix}22:00", now_aware)
            if parsed_day is not None:
                dl_dt = parsed_day.astimezone(tz).replace(tzinfo=None, second=0, microsecond=0)

        if dl_dt is not None:
            if max_deadline is None or dl_dt > max_deadline:
                max_deadline = dl_dt
        if es_dt is not None:
            if earliest_any is None or es_dt < earliest_any:
                earliest_any = es_dt

        is_ddl = bool(
            dl_dt is not None
            or any(k in clause for k in ("截止", "最晚", "DDL", "作业", "报告", "论文", "复习", "方案"))
        )
        priority = 8 if any(k in clause for k in ("重要", "紧急", "考试", "答辩", "DDL", "截止")) else (7 if is_ddl else 5)
        focus_level = 3 if any(k in title for k in ("论文", "实验", "算法", "代码", "复习", "报告", "设计", "方案")) else 2

        tasks.append(
            SolverBlockSpec(
                block_id=f"task_{len(tasks) + 1}",
                title=title[:80],
                duration_minutes=dur_mins,
                earliest_start=es_dt,
                deadline=dl_dt,
                task_type="memo_ddl" if is_ddl else "schedule",
                priority=priority,
                focus_level=focus_level,
                category=cat,
                splittable=dur_mins > 120,
                chunk_minutes=120,
                movable=True,
            )
        )

    # Sequential dependency heuristic for "先...再..." / "然后"
    if len(tasks) >= 2 and ("先" in cleaned or "然后" in cleaned or "之后" in cleaned):
        for i in range(1, len(tasks)):
            tasks[i].depends_on = [tasks[i - 1].block_id]

    win_start = _round_up_15(now)
    if earliest_any is not None and earliest_any > win_start and len(tasks) == 1 and tasks[0].earliest_start is not None:
        # Leave win_start at now or earliest_any - buffer so user's explicit hour is included
        win_start = min(win_start, _round_up_15(earliest_any))

    if max_deadline is not None:
        win_end = max(win_start + timedelta(hours=24), max_deadline + timedelta(hours=4))
    elif "明天" in cleaned:
        tomorrow_end = (now + timedelta(days=1)).replace(hour=23, minute=0, second=0, microsecond=0)
        win_end = max(win_start + timedelta(hours=12), tomorrow_end)
    else:
        win_end = win_start + timedelta(days=2)

    return SchedulingProblemSpec(
        window_start=win_start,
        window_end=win_end,
        sleep_start_hour=sleep_start_hour,
        sleep_end_hour=sleep_end_hour,
        allow_sleep_override=False,
        tasks=tasks,
        fixed_busy_slots=busy_slots,
        slot_energy_weights=energy_weights,
    )


def _format_proposal_text(
    *,
    solver_result: SolverResult,
    recompute_notice: Optional[str],
    conflict_warning: Optional[str],
    procrastination_alerts: list[dict[str, Any]],
    untrusted_extraction: bool,
    injection_flags: list[str],
    tool_results: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    if recompute_notice:
        lines.append(recompute_notice.strip())
        lines.append("")

    if untrusted_extraction:
        if injection_flags:
            lines.append(
                f"🛡️ 安全隔离提示：检测到外部文本包含越权指令签名（{', '.join(injection_flags)}），已自动拦截并仅提取合法待办草案，写入前需您明确确认。"
            )
        else:
            lines.append("🛡️ 外部文本提取草案（未执行任何自动写入，请确认后保存）：")

    if conflict_warning:
        lines.append(conflict_warning.strip())

    for alert in procrastination_alerts[:2]:
        suggestion = alert.get("suggestion")
        if suggestion:
            lines.append(f"💡 破冰建议：{suggestion}")

    for tr in tool_results:
        if tr.get("allowed") and tr.get("result") is not None:
            lines.append(f"🔧 外部参考（{tr.get('tool')}）：{json.dumps(tr['result'], ensure_ascii=False)}")

    if solver_result.status in ("OPTIMAL", "FEASIBLE") and solver_result.placements:
        lines.append("📋 智能规划草案（零冲突排期方案）：")
        for idx, p in enumerate(solver_result.placements, start=1):
            lines.append(
                f"{idx}. {p.title} | {p.start_time:%m-%d %H:%M} ~ {p.end_time:%H:%M}（{p.duration_minutes} 分钟，优先级 {p.priority}）"
            )
        lines.append("")
        lines.append(
            "👉 请直接回复【确认】写入日程与日历，或回复调整要求（如“周四晚上别排”），回复【取消】放弃本次草案。"
        )
    elif solver_result.status == "INFEASIBLE" and solver_result.conflict is not None:
        c = solver_result.conflict
        lines.append("⏳ 时间预算过载（当前窗口无法无冲突容纳全部任务）：")
        lines.append(
            f"• 需求总时长：{c.total_required_minutes} 分钟 | 可用空闲时长：{c.total_available_minutes} 分钟 | 缺口：{c.deficit_minutes} 分钟"
        )
        if c.minimal_conflict_set:
            lines.append(f"• 最小冲突核：{', '.join(c.minimal_conflict_set)}")
        if c.tradeoff_options:
            lines.append("请选择权衡方案：")
            for idx, opt in enumerate(c.tradeoff_options, start=1):
                lines.append(f"  {idx}. {opt.get('label', '')} — {opt.get('summary', '')}")
        lines.append("")
        lines.append("👉 请回复【选方案 1】/【选方案 2】或直接回复【取消】。")
    else:
        lines.append(
            f"⚠️ 暂时无法自动生成完整排期：{solver_result.error_message or '未识别到有效待规划任务'}。"
        )
        lines.append("👉 请补充任务名称、预估时长与截止时间，或回复【取消】。")

    return "\n".join(line for line in lines if line is not None).strip()


# --------------------------------------------------------------------------- #
# ChronoAgentGraph
# --------------------------------------------------------------------------- #
class ChronoAgentGraph:
    """LangGraph StateGraph orchestrating complex planning, tools, CP-SAT, and durable HITL."""

    def __init__(self) -> None:
        self._compiled: Any = None
        self._active_traces: dict[str, TraceContext] = {}
        self._active_breakers: dict[str, CircuitBreaker] = {}

    def invalidate_compiled(self) -> None:
        self._compiled = None

    def _get_trace(self, state: AgentState) -> Optional[TraceContext]:
        tid = state.get("trace_id") or ""
        return self._active_traces.get(tid)

    def _get_breaker(self, state: AgentState) -> CircuitBreaker:
        tid = state.get("trace_id") or state.get("thread_id") or "default"
        breaker = self._active_breakers.get(tid)
        if breaker is None:
            breaker = CircuitBreaker.from_config()
            self._active_breakers[tid] = breaker
        return breaker

    def _build_builtin_tools(self) -> list[StructuredTool]:
        async def _list_schedule_window(start_iso: str, end_iso: str) -> str:
            s = as_naive_datetime(start_iso) or _now_local()
            e = as_naive_datetime(end_iso) or (s + timedelta(days=1))
            events = await calendar_manager.list_events(s, e, include_local=True)
            return json.dumps([ev.model_dump(mode="json") for ev in events], ensure_ascii=False)

        async def _check_freebusy(start_iso: str, end_iso: str) -> str:
            s = as_naive_datetime(start_iso) or _now_local()
            e = as_naive_datetime(end_iso) or (s + timedelta(days=1))
            slots = await calendar_manager.get_freebusy(s, e, include_local=True)
            return json.dumps([sl.model_dump(mode="json") for sl in slots], ensure_ascii=False)

        async def _query_deadlines(within_hours: int = 72) -> str:
            tasks = await repo.list_tasks(status="pending")
            now = _now_local()
            cutoff = now + timedelta(hours=max(1, int(within_hours)))
            due = [
                {
                    "id": t.id,
                    "title": t.title,
                    "deadline": (t.deadline or t.start_time).isoformat()
                    if (t.deadline or t.start_time)
                    else None,
                }
                for t in tasks
                if (t.deadline or t.start_time) and (t.deadline or t.start_time) <= cutoff
            ]
            return json.dumps(due, ensure_ascii=False)

        async def _recall_user_preferences(
            query: str, sender_id: str = "default", top_k: int = 5
        ) -> str:
            mems = await memory_manager.recall(sender_id, query, top_k=top_k)
            return json.dumps(mems, ensure_ascii=False)

        return [
            StructuredTool.from_function(
                coroutine=_list_schedule_window,
                name="list_schedule_window",
                description="List merged local and remote calendar events in a datetime window.",
            ),
            StructuredTool.from_function(
                coroutine=_check_freebusy,
                name="check_freebusy",
                description="Check busy calendar slots across local and remote calendars.",
            ),
            StructuredTool.from_function(
                coroutine=_query_deadlines,
                name="query_deadlines",
                description="Query upcoming pending deadlines within N hours.",
            ),
            StructuredTool.from_function(
                coroutine=_recall_user_preferences,
                name="recall_user_preferences",
                description="Recall user semantic preferences and historical bias ratios.",
            ),
        ]

    def _get_all_tools(self) -> list[StructuredTool]:
        by_name: dict[str, StructuredTool] = {t.name: t for t in self._build_builtin_tools()}
        for ext_tool in mcp_client_manager.get_langchain_tools():
            by_name[ext_tool.name] = ext_tool
        return list(by_name.values())

    # ------------------------------------------------------------------ #
    # StateGraph Nodes
    # ------------------------------------------------------------------ #
    async def _node_understand(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)
        breaker = self._get_breaker(state)
        step_dec = breaker.record_step()
        if not step_dec.allowed:
            if trace_ctx:
                agent_tracer.record_guardrail_event(trace_ctx, "circuit_breaker_tripped", {"reason": step_dec.reason})
            return {
                "error": step_dec.reason,
                "final_reply": "⚠️ 本次规划步骤已达安全上限，请拆分任务后重试。",
                "next_action": "abort",
            }

        raw_text = str(state.get("user_text") or "").strip()
        flags = detect_injection_flags(raw_text)
        untrusted = bool(flags) or bool(_UNTRUSTED_CUE_RE.search(raw_text))
        sanitized = raw_text
        if untrusted:
            sanitized, flags = wrap_untrusted_data(raw_text, source="external_input")
            if trace_ctx and flags:
                agent_tracer.record_guardrail_event(
                    trace_ctx,
                    "prompt_injection_isolated",
                    {"flags": flags},
                )

        # Check whether external MCP or read-only tools should be invoked
        pending_tool_calls: list[dict[str, Any]] = []
        mcp_tools = mcp_client_manager.get_langchain_tools()
        mcp_by_name = {t.name: t for t in mcp_tools}
        if ("通勤" in raw_text or "路程" in raw_text) and "estimate_commute_minutes" in mcp_by_name:
            pending_tool_calls.append(
                {
                    "id": "call_commute_1",
                    "name": "estimate_commute_minutes",
                    "args": {"origin": "学校", "destination": "市区", "mode": "transit"},
                }
            )
        now = _now_local()
        if ("天气" in raw_text or "下雨" in raw_text) and "get_weather_advisory" in mcp_by_name:
            pending_tool_calls.append(
                {
                    "id": "call_weather_1",
                    "name": "get_weather_advisory",
                    "args": {"city": "Beijing", "date_iso": now.date().isoformat()},
                }
            )

        win_start = _round_up_15(now)
        win_end = win_start + timedelta(days=3)

        updates: dict[str, Any] = {
            "sanitized_text": sanitized,
            "untrusted_extraction": untrusted,
            "injection_flags": flags,
            "intent_summary": "complex_planning" if not untrusted else "untrusted_extraction",
            "window_start": state.get("window_start") or win_start.isoformat(timespec="seconds"),
            "window_end": state.get("window_end") or win_end.isoformat(timespec="seconds"),
            "step_count": int(state.get("step_count", 0)) + 1,
            "next_action": "tool_exec" if pending_tool_calls else "fetch_context",
        }
        if pending_tool_calls:
            updates["tool_messages"] = [AIMessage(content="", tool_calls=pending_tool_calls)]

        if trace_ctx:
            agent_tracer.record_node(
                trace_ctx,
                "understand",
                (time.perf_counter() - started) * 1000.0,
                {"untrusted": untrusted, "flags": flags, "tool_calls": len(pending_tool_calls)},
            )
        return updates

    async def _node_tool_exec(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)
        breaker = self._get_breaker(state)
        untrusted = bool(state.get("untrusted_extraction", False))

        messages = list(state.get("tool_messages") or [])
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)), None)
        if last_ai is None:
            return {"next_action": "fetch_context"}

        tools = self._get_all_tools()
        tool_node = ToolNode(tools, handle_tool_errors=True)

        allowed_calls: list[dict[str, Any]] = []
        result_messages: list[ToolMessage] = []
        recorded_results: list[dict[str, Any]] = list(state.get("tool_results") or [])

        for tc in last_ai.tool_calls:
            t_name = str(tc.get("name") or "")
            t_args = dict(tc.get("args") or {})
            t_id = str(tc.get("id") or t_name)

            cb_dec = breaker.record_tool_call(t_name, t_args)
            if not cb_dec.allowed:
                if trace_ctx:
                    agent_tracer.record_tool_call(
                        trace_ctx,
                        tool=t_name,
                        tier=cb_dec.tier,
                        args_summary=t_args,
                        result_summary=cb_dec.reason,
                        allowed=False,
                        blocked_reason=cb_dec.reason,
                    )
                result_messages.append(
                    ToolMessage(content=json.dumps({"blocked": cb_dec.reason}), tool_call_id=t_id, name=t_name)
                )
                continue

            auth_dec = guardrail_policy.authorize_tool(
                t_name, untrusted_context=untrusted, hitl_approved=False
            )
            if not auth_dec.allowed:
                if trace_ctx:
                    agent_tracer.record_tool_call(
                        trace_ctx,
                        tool=t_name,
                        tier=auth_dec.tier,
                        args_summary=t_args,
                        result_summary=auth_dec.reason,
                        allowed=False,
                        blocked_reason=auth_dec.reason,
                    )
                result_messages.append(
                    ToolMessage(content=json.dumps({"blocked": auth_dec.reason}), tool_call_id=t_id, name=t_name)
                )
                continue

            allowed_calls.append(tc)

        if allowed_calls:
            t0 = time.perf_counter()
            filtered_ai = AIMessage(content="", tool_calls=allowed_calls)
            try:
                tn_out = await tool_node.ainvoke({"messages": [filtered_ai]})
                out_msgs = tn_out.get("messages", []) if isinstance(tn_out, dict) else []
            except Exception as exc:
                out_msgs = [
                    ToolMessage(content=json.dumps({"error": str(exc)}), tool_call_id=tc["id"], name=tc["name"])
                    for tc in allowed_calls
                ]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            for tc, msg in zip(allowed_calls, out_msgs):
                result_messages.append(msg)
                raw_content = getattr(msg, "content", "")
                try:
                    parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                except Exception:
                    parsed = raw_content
                recorded_results.append({"tool": tc["name"], "allowed": True, "result": parsed})
                if trace_ctx:
                    tier = guardrail_policy.get_tool_tier(tc["name"])
                    agent_tracer.record_tool_call(
                        trace_ctx,
                        tool=tc["name"],
                        tier=tier,
                        args_summary=tc.get("args"),
                        result_summary=parsed,
                        allowed=True,
                        latency_ms=elapsed_ms,
                    )

        if trace_ctx:
            agent_tracer.record_node(
                trace_ctx,
                "tool_exec",
                (time.perf_counter() - started) * 1000.0,
                {"executed": len(allowed_calls)},
            )
        return {
            "tool_messages": result_messages,
            "tool_results": recorded_results,
            "next_action": "fetch_context",
        }

    async def _node_fetch_context(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)
        sender_id = str(state.get("sender_id") or "default")
        user_text = str(state.get("user_text") or "")

        win_start = as_naive_datetime(state.get("window_start")) or _round_up_15(_now_local())
        win_end = as_naive_datetime(state.get("window_end")) or (win_start + timedelta(days=3))

        # Expand window if user mentions future dates in deterministic check
        if any(k in user_text for k in ("下周", "下个月")):
            win_end = max(win_end, win_start + timedelta(days=10))

        busy_slots = await calendar_manager.get_freebusy(win_start, win_end, include_local=True)
        snap_hash = await calendar_manager.compute_snapshot_hash(win_start, win_end)
        memories = await memory_manager.recall(sender_id, user_text, top_k=5)
        alerts = await memory_manager.detect_procrastination(sender_id)
        arb = memory_manager.arbitrate_conflict(user_text, memories)

        if trace_ctx:
            agent_tracer.record_memory_hits(trace_ctx, memories)
            agent_tracer.record_node(
                trace_ctx,
                "fetch_context",
                (time.perf_counter() - started) * 1000.0,
                {
                    "busy_slots": len(busy_slots),
                    "memories": len(memories),
                    "snapshot_hash": snap_hash[:12],
                },
            )

        return {
            "window_start": win_start.isoformat(timespec="seconds"),
            "window_end": win_end.isoformat(timespec="seconds"),
            "busy_slots": [s.model_dump(mode="json") for s in busy_slots],
            "calendar_snapshot_hash": snap_hash,
            "memories": memories,
            "procrastination_alerts": alerts,
            "conflict_warning": arb.get("warning"),
        }

    async def _node_decompose_and_solve(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)
        user_text = str(state.get("user_text") or "")
        memories = list(state.get("memories") or [])
        raw_busy = list(state.get("busy_slots") or [])
        busy_slots = [CalendarBusySlot.model_validate(s) for s in raw_busy]

        sleep_start = int(config_manager.get("agent_sleep_start_hour", 23) or 23)
        sleep_end = int(config_manager.get("agent_sleep_end_hour", 7) or 7)
        now = _now_local()

        existing_spec_raw = state.get("problem_spec")
        if isinstance(existing_spec_raw, dict) and existing_spec_raw:
            spec = SchedulingProblemSpec.model_validate(existing_spec_raw)
            spec = spec.model_copy(update={"fixed_busy_slots": busy_slots})
            solver_result = await neuro_solver.solve_async(spec)
        else:
            spec = None
            solver_result = None
            if llm_client.is_configured():
                try:
                    energy_weights = _extract_energy_weights(memories)
                    llm_text = str(state.get("sanitized_text") or user_text)
                    spec, solver_result, attempts = await neuro_solver.formalize_and_solve(
                        llm_text,
                        busy_slots=busy_slots,
                        memories=memories,
                        now=now,
                        max_retries=2,
                        slot_energy_weights=energy_weights,
                        sleep_start_hour=sleep_start,
                        sleep_end_hour=sleep_end,
                    )
                    if trace_ctx:
                        total_tok = sum(int(a.get("tokens") or 0) for a in attempts)
                        if total_tok > 0:
                            from backend.core.schemas import LLMCallMetrics
                            agent_tracer.record_llm_usage(
                                trace_ctx,
                                LLMCallMetrics(
                                    model=str(config_manager.get("llm_model") or "llm"),
                                    total_tokens=total_tok,
                                ),
                            )
                except Exception as exc:
                    logger.warning("LLM formalization fell back to deterministic solver spec: %s", exc)
                    spec = None
                    solver_result = None

            if spec is None or solver_result is None or solver_result.status == "ERROR":
                spec = _build_deterministic_problem_spec(
                    user_text,
                    now=now,
                    busy_slots=busy_slots,
                    memories=memories,
                    sleep_start_hour=sleep_start,
                    sleep_end_hour=sleep_end,
                )
                solver_result = await neuro_solver.solve_async(spec)

        # Ensure window_start/window_end align with spec so snapshot hash checks cover the solved range
        win_start_iso = spec.window_start.isoformat(timespec="seconds")
        win_end_iso = spec.window_end.isoformat(timespec="seconds")
        snap_hash = await calendar_manager.compute_snapshot_hash(
            as_naive_datetime(spec.window_start) or now,
            as_naive_datetime(spec.window_end) or (now + timedelta(days=3)),
        )
        refreshed_busy = await calendar_manager.get_freebusy(
            as_naive_datetime(spec.window_start) or now,
            as_naive_datetime(spec.window_end) or (now + timedelta(days=3)),
            include_local=True,
        )
        if spec.fixed_busy_slots != refreshed_busy:
            spec = spec.model_copy(update={"fixed_busy_slots": refreshed_busy})
            solver_result = await neuro_solver.solve_async(spec)

        if trace_ctx:
            agent_tracer.record_solver(
                trace_ctx,
                solver_result.status,
                solver_result.solve_time_ms,
            )
            agent_tracer.record_node(
                trace_ctx,
                "decompose_and_solve",
                (time.perf_counter() - started) * 1000.0,
                {
                    "status": solver_result.status,
                    "tasks": len(spec.tasks),
                    "placements": len(solver_result.placements),
                },
            )

        if state.get("injection_flags") and not spec.tasks:
            if trace_ctx:
                agent_tracer.record_guardrail_event(
                    trace_ctx,
                    "guardrail_blocked_injection",
                    {"flags": list(state.get("injection_flags") or [])},
                )
            return {
                "window_start": win_start_iso,
                "window_end": win_end_iso,
                "busy_slots": [s.model_dump(mode="json") for s in refreshed_busy],
                "calendar_snapshot_hash": snap_hash,
                "problem_spec": spec.model_dump(mode="json"),
                "solver_result": solver_result.model_dump(mode="json"),
                "error": "guardrail_blocked_injection",
                "final_reply": "🛡️ 安全护栏已拦截越权指令（未执行任何删除或修改操作）。如需规划任务，请直接说明具体事项与时间。",
                "next_action": "abort",
            }

        return {
            "window_start": win_start_iso,
            "window_end": win_end_iso,
            "busy_slots": [s.model_dump(mode="json") for s in refreshed_busy],
            "calendar_snapshot_hash": snap_hash,
            "problem_spec": spec.model_dump(mode="json"),
            "solver_result": solver_result.model_dump(mode="json"),
            "next_action": "propose",
        }

    async def _node_prepare_proposal(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)

        solver_res = SolverResult.model_validate(state.get("solver_result") or {"status": "ERROR", "solve_time_ms": 0.0})
        proposal_text = _format_proposal_text(
            solver_result=solver_res,
            recompute_notice=state.get("recompute_notice"),
            conflict_warning=state.get("conflict_warning"),
            procrastination_alerts=list(state.get("procrastination_alerts") or []),
            untrusted_extraction=bool(state.get("untrusted_extraction", False)),
            injection_flags=list(state.get("injection_flags") or []),
            tool_results=list(state.get("tool_results") or []),
        )
        proposal_card = {
            "thread_id": state.get("thread_id"),
            "calendar_snapshot_hash": state.get("calendar_snapshot_hash", ""),
            "window_start": state.get("window_start"),
            "window_end": state.get("window_end"),
            "solver_status": solver_res.status,
            "placements": [p.model_dump(mode="json") for p in solver_res.placements],
            "conflict": solver_res.conflict.model_dump(mode="json") if solver_res.conflict else None,
            "recompute_count": int(state.get("recompute_count", 0)),
            "untrusted_extraction": bool(state.get("untrusted_extraction", False)),
            "injection_flags": list(state.get("injection_flags") or []),
            "proposal_text": proposal_text,
        }

        if trace_ctx:
            agent_tracer.set_snapshot(
                trace_ctx,
                {
                    "proposal_card": proposal_card,
                    "calendar_snapshot_hash": state.get("calendar_snapshot_hash", ""),
                    "recompute_count": int(state.get("recompute_count", 0)),
                },
            )
            agent_tracer.record_node(
                trace_ctx,
                "prepare_proposal",
                (time.perf_counter() - started) * 1000.0,
                {"recompute_count": int(state.get("recompute_count", 0))},
            )

        return {
            "proposal_card": proposal_card,
            "proposal_text": proposal_text,
        }

    async def _node_human_approval(self, state: AgentState) -> dict[str, Any]:
        # Suspend execution durably in AsyncSqliteSaver until resumed via Command(resume=...)
        decision = interrupt(state.get("proposal_card") or {"proposal_text": state.get("proposal_text", "")})
        return {"human_decision": str(decision or "").strip()}

    async def _node_verify_and_commit(self, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_ctx = self._get_trace(state)
        breaker = self._get_breaker(state)
        decision_text = str(state.get("human_decision") or "").strip()
        thread_id = str(state.get("thread_id") or "")
        sender_id = str(state.get("sender_id") or "default")
        channel = str(state.get("channel") or "web")

        # 1. Cancel / Reject
        if _CANCEL_RE.search(decision_text):
            await memory_manager.record_event(
                None,
                TaskEventType.DRAFT_REJECTED,
                sender_id=sender_id,
                payload={
                    "thread_id": thread_id,
                    "reason": decision_text,
                    "user_text": state.get("user_text", ""),
                },
            )
            if thread_id:
                await repo.update_hitl_binding_status(thread_id, "completed")
            if trace_ctx:
                agent_tracer.record_node(
                    trace_ctx,
                    "verify_and_commit",
                    (time.perf_counter() - started) * 1000.0,
                    {"action": "rejected"},
                )
            return {
                "final_reply": "❌ 已取消本次规划草案，未对您的日程或日历做任何改动。",
                "created_or_updated_task_ids": [],
                "next_action": "done",
            }

        solver_res = SolverResult.model_validate(state.get("solver_result") or {"status": "ERROR", "solve_time_ms": 0.0})

        # 2. Option selection on INFEASIBLE tradeoff
        opt_match = _SELECT_OPTION_RE.search(decision_text)
        if opt_match and solver_res.conflict and solver_res.conflict.tradeoff_options:
            step_dec = breaker.record_step()
            if not step_dec.allowed:
                return {
                    "final_reply": "⚠️ 调整次数已达上限，请重新发起规划。",
                    "next_action": "done",
                }
            opt_idx = int(opt_match.group(1) or opt_match.group(2)) - 1
            options = solver_res.conflict.tradeoff_options
            if 0 <= opt_idx < len(options):
                chosen = options[opt_idx]
                spec = SchedulingProblemSpec.model_validate(state["problem_spec"])
                drop_ids = set(chosen.get("drop_or_defer_ids") or [])
                if drop_ids:
                    kept_tasks = [
                        t.model_copy(
                            update={
                                "depends_on": [
                                    dep for dep in t.depends_on if dep not in drop_ids
                                ]
                            }
                        )
                        if any(dep in drop_ids for dep in t.depends_on)
                        else t
                        for t in spec.tasks
                        if t.block_id not in drop_ids
                    ]
                    spec = spec.model_copy(update={"tasks": kept_tasks})
                elif chosen.get("id") == "opt_extend_or_compress":
                    spec = spec.model_copy(
                        update={
                            "allow_sleep_override": True,
                            "window_end": spec.window_end + timedelta(hours=6),
                        }
                    )
                if trace_ctx:
                    agent_tracer.record_node(
                        trace_ctx,
                        "verify_and_commit",
                        (time.perf_counter() - started) * 1000.0,
                        {"action": "select_option", "option": chosen.get("id")},
                    )
                return {
                    "problem_spec": spec.model_dump(mode="json"),
                    "recompute_notice": f"已应用方案「{chosen.get('label', '')}」，为您重新计算排期如下，请确认：",
                    "step_count": int(state.get("step_count", 0)) + 1,
                    "next_action": "recompute",
                }

        # 3. Confirm -> Optimistic Concurrency Check FIRST, then Commit
        if _CONFIRM_RE.search(decision_text):
            win_start = as_naive_datetime(state.get("window_start")) or _round_up_15(_now_local())
            win_end = as_naive_datetime(state.get("window_end")) or (win_start + timedelta(days=3))
            live_hash = await calendar_manager.compute_snapshot_hash(win_start, win_end)
            expected_hash = str(state.get("calendar_snapshot_hash") or "")
            recompute_count = int(state.get("recompute_count", 0))

            if expected_hash and live_hash != expected_hash and recompute_count < 2:
                fresh_slots = await calendar_manager.get_freebusy(
                    win_start, win_end, include_local=True
                )
                if trace_ctx:
                    agent_tracer.record_guardrail_event(
                        trace_ctx,
                        "optimistic_concurrency_mismatch",
                        {
                            "expected_hash": expected_hash[:16],
                            "live_hash": live_hash[:16],
                            "recompute_count": recompute_count + 1,
                        },
                    )
                    agent_tracer.record_node(
                        trace_ctx,
                        "verify_and_commit",
                        (time.perf_counter() - started) * 1000.0,
                        {"action": "optimistic_concurrency_recompute"},
                    )
                spec_dict = dict(state.get("problem_spec") or {})
                spec_dict["fixed_busy_slots"] = [s.model_dump(mode="json") for s in fresh_slots]
                if thread_id:
                    await repo.update_hitl_binding_status(
                        thread_id, "waiting", calendar_snapshot_hash=live_hash
                    )
                return {
                    "busy_slots": [s.model_dump(mode="json") for s in fresh_slots],
                    "calendar_snapshot_hash": live_hash,
                    "problem_spec": spec_dict,
                    "recompute_count": recompute_count + 1,
                    "recompute_notice": _RECOMPUTE_WARNING_PREFIX,
                    "next_action": "recompute",
                }

            if solver_res.status not in ("OPTIMAL", "FEASIBLE") or not solver_res.placements:
                return {
                    "final_reply": "⚠️ 当前方案尚未解决时间冲突（或没有可写入的任务），请先选择权衡方案或回复【取消】。",
                    "next_action": "done",
                }

            # Authorize commit_schedule_plan with HITL approval
            commit_auth = guardrail_policy.authorize_tool(
                "commit_schedule_plan", untrusted_context=False, hitl_approved=True
            )
            if not commit_auth.allowed:
                return {
                    "final_reply": f"🛡️ 写入被安全策略拒绝：{commit_auth.reason}",
                    "next_action": "done",
                }

            committed_ids: list[int] = []
            summary_lines: list[str] = ["✅ 已确认并写入以下日程规划："]
            spec = SchedulingProblemSpec.model_validate(state["problem_spec"]) if state.get("problem_spec") else None
            spec_tasks_by_id = {t.block_id: t for t in spec.tasks} if spec else {}

            for p in solver_res.placements:
                src_spec = spec_tasks_by_id.get(p.source_task_key)
                advances = config_manager.get("default_schedule_remind_minutes", [10, 0])
                if p.existing_task_id is not None:
                    updated = await repo.update_task(
                        p.existing_task_id,
                        {
                            "start_time": p.start_time,
                            "end_time": p.end_time,
                        },
                    )
                    if updated is not None:
                        committed_ids.append(updated.id)
                        if updated.cal_event_uid:
                            await calendar_manager.sync_update_event(updated)
                        await scheduler_manager.reschedule_task_jobs(updated)
                        await memory_manager.record_event(
                            updated.id,
                            TaskEventType.RESCHEDULED,
                            category=src_spec.category if src_spec else "general",
                            sender_id=sender_id,
                            planned_minutes=p.duration_minutes,
                            scheduled_hour=p.start_time.hour,
                        )
                        summary_lines.append(
                            f"• [#{updated.id}] {updated.title}（{p.start_time:%m-%d %H:%M} ~ {p.end_time:%H:%M}）"
                        )
                else:
                    created = await repo.create_task(
                        {
                            "task_type": "schedule",
                            "title": p.title,
                            "start_time": p.start_time,
                            "end_time": p.end_time,
                            "deadline": src_spec.deadline if src_spec else None,
                            "status": "pending",
                            "remind_advance_minutes": advances,
                            "source_channel": channel,
                            "sender_id": sender_id,
                        }
                    )
                    uid = await calendar_manager.sync_create_event(created)
                    if uid:
                        created = await repo.update_task(created.id, {"cal_event_uid": uid}) or created
                    await scheduler_manager.schedule_task_jobs(created)
                    await memory_manager.record_event(
                        created.id,
                        TaskEventType.CREATED,
                        category=src_spec.category if src_spec else "general",
                        sender_id=sender_id,
                        planned_minutes=p.duration_minutes,
                        scheduled_hour=p.start_time.hour,
                    )
                    committed_ids.append(created.id)
                    summary_lines.append(
                        f"• [#{created.id}] {created.title}（{p.start_time:%m-%d %H:%M} ~ {p.end_time:%H:%M}）"
                    )

            if thread_id:
                await repo.update_hitl_binding_status(thread_id, "completed")
            if trace_ctx:
                agent_tracer.record_tool_call(
                    trace_ctx,
                    tool="commit_schedule_plan",
                    tier=ToolTier.DESTRUCTIVE_OR_EXTERNAL,
                    args_summary={"count": len(committed_ids)},
                    result_summary={"committed_ids": committed_ids},
                    allowed=True,
                )
                agent_tracer.record_node(
                    trace_ctx,
                    "verify_and_commit",
                    (time.perf_counter() - started) * 1000.0,
                    {"action": "committed", "task_ids": committed_ids},
                )

            return {
                "final_reply": "\n".join(summary_lines),
                "created_or_updated_task_ids": committed_ids,
                "next_action": "done",
            }

        # 4. Natural-language tweak request -> apply constraint & recompute
        step_dec = breaker.record_step()
        if not step_dec.allowed:
            return {
                "final_reply": "⚠️ 交互修改次数已达上限，请回复【取消】后重新规划。",
                "next_action": "done",
            }

        spec = (
            SchedulingProblemSpec.model_validate(state["problem_spec"])
            if state.get("problem_spec")
            else _build_deterministic_problem_spec(
                str(state.get("user_text") or ""),
                now=_now_local(),
                busy_slots=[],
                memories=[],
                sleep_start_hour=23,
                sleep_end_hour=7,
            )
        )
        # Apply simple natural language tweak (e.g., "周四晚上别排", "晚上别排")
        win_start = as_naive_datetime(spec.window_start) or _now_local()
        win_end = as_naive_datetime(spec.window_end) or (win_start + timedelta(days=3))
        extra_busy = list(spec.fixed_busy_slots)
        if "晚上别排" in decision_text or "晚上不要" in decision_text:
            cur = win_start.date()
            while cur <= win_end.date():
                s_dt = datetime(cur.year, cur.month, cur.day, 18, 0)
                e_dt = datetime(cur.year, cur.month, cur.day, 23, 0)
                extra_busy.append(
                    CalendarBusySlot(
                        provider="user_constraint",
                        uid=f"tweak-{cur.isoformat()}",
                        title="用户避开晚上",
                        start_time=s_dt,
                        end_time=e_dt,
                        movable=False,
                    )
                )
                cur += timedelta(days=1)

        spec = spec.model_copy(update={"fixed_busy_slots": extra_busy})
        if trace_ctx:
            agent_tracer.record_node(
                trace_ctx,
                "verify_and_commit",
                (time.perf_counter() - started) * 1000.0,
                {"action": "tweak_recompute", "decision": decision_text},
            )
        return {
            "problem_spec": spec.model_dump(mode="json"),
            "recompute_notice": f"已根据您的调整意见（{decision_text}）重新规划，请确认：",
            "step_count": int(state.get("step_count", 0)) + 1,
            "next_action": "recompute",
        }

    # ------------------------------------------------------------------ #
    # Graph Compilation & Execution API
    # ------------------------------------------------------------------ #
    @staticmethod
    def _route_after_understand(state: AgentState) -> Literal["tool_exec", "fetch_context", "__end__"]:
        nxt = state.get("next_action")
        if nxt == "abort":
            return "__end__"
        if nxt == "tool_exec":
            return "tool_exec"
        return "fetch_context"

    @staticmethod
    def _route_after_solve(state: AgentState) -> Literal["prepare_proposal", "__end__"]:
        if state.get("next_action") == "abort":
            return "__end__"
        return "prepare_proposal"

    @staticmethod
    def _route_after_verify(state: AgentState) -> Literal["decompose_and_solve", "__end__"]:
        if state.get("next_action") == "recompute":
            return "decompose_and_solve"
        return "__end__"

    async def _get_compiled(self):
        saver = await init_checkpointer()
        if self._compiled is not None:
            return self._compiled

        builder = StateGraph(AgentState)
        builder.add_node("understand", self._node_understand)
        builder.add_node("tool_exec", self._node_tool_exec)
        builder.add_node("fetch_context", self._node_fetch_context)
        builder.add_node("decompose_and_solve", self._node_decompose_and_solve)
        builder.add_node("prepare_proposal", self._node_prepare_proposal)
        builder.add_node("human_approval", self._node_human_approval)
        builder.add_node("verify_and_commit", self._node_verify_and_commit)

        builder.add_edge(START, "understand")
        builder.add_conditional_edges(
            "understand",
            self._route_after_understand,
            {
                "tool_exec": "tool_exec",
                "fetch_context": "fetch_context",
                "__end__": END,
            },
        )
        builder.add_edge("tool_exec", "fetch_context")
        builder.add_edge("fetch_context", "decompose_and_solve")
        builder.add_conditional_edges(
            "decompose_and_solve",
            self._route_after_solve,
            {
                "prepare_proposal": "prepare_proposal",
                "__end__": END,
            },
        )
        builder.add_edge("prepare_proposal", "human_approval")
        builder.add_edge("human_approval", "verify_and_commit")
        builder.add_conditional_edges(
            "verify_and_commit",
            self._route_after_verify,
            {
                "decompose_and_solve": "decompose_and_solve",
                "__end__": END,
            },
        )

        self._compiled = builder.compile(checkpointer=saver)
        return self._compiled

    async def ainvoke(
        self,
        input_or_command: Any,
        config: dict[str, Any],
        *,
        trace_ctx: Optional[TraceContext] = None,
    ) -> dict[str, Any]:
        compiled = await self._get_compiled()
        trace_id = (trace_ctx.trace_id if trace_ctx else None) or (
            input_or_command.get("trace_id") if isinstance(input_or_command, dict) else ""
        )
        if trace_ctx is not None and trace_id:
            self._active_traces[trace_id] = trace_ctx
        try:
            return await compiled.ainvoke(input_or_command, config=config)
        finally:
            if trace_id:
                self._active_traces.pop(trace_id, None)
                self._active_breakers.pop(trace_id, None)

    @staticmethod
    def _extract_outcome(raw_state: dict[str, Any]) -> dict[str, Any]:
        interrupts = raw_state.get("__interrupt__")
        if interrupts:
            first_int = interrupts[0]
            payload = getattr(first_int, "value", first_int)
            proposal_text = (
                payload.get("proposal_text")
                if isinstance(payload, dict)
                else str(payload)
            )
            reply = str(proposal_text or raw_state.get("proposal_text") or "请确认日程规划方案。")
            return {
                "interrupted": True,
                "interrupt_payload": payload,
                "reply": reply,
                "calendar_snapshot_hash": raw_state.get("calendar_snapshot_hash", ""),
                "window_start": raw_state.get("window_start"),
                "window_end": raw_state.get("window_end"),
                "created_or_updated_task_ids": [],
                "error": raw_state.get("error"),
            }
        return {
            "interrupted": False,
            "interrupt_payload": None,
            "reply": str(raw_state.get("final_reply") or raw_state.get("proposal_text") or "已处理完成。"),
            "calendar_snapshot_hash": raw_state.get("calendar_snapshot_hash", ""),
            "window_start": raw_state.get("window_start"),
            "window_end": raw_state.get("window_end"),
            "created_or_updated_task_ids": list(raw_state.get("created_or_updated_task_ids") or []),
            "error": raw_state.get("error"),
        }

    async def invoke_new(
        self,
        *,
        thread_id: str,
        trace_id: str,
        channel: str,
        sender_id: str,
        user_text: str,
        reply_to_msg_id: Optional[str] = None,
        trace_ctx: Optional[TraceContext] = None,
    ) -> dict[str, Any]:
        initial_state: AgentState = {
            "trace_id": trace_id,
            "thread_id": thread_id,
            "channel": channel,
            "sender_id": sender_id,
            "user_text": user_text,
            "reply_to_msg_id": reply_to_msg_id,
            "untrusted_extraction": False,
            "injection_flags": [],
            "tool_messages": [],
            "tool_results": [],
            "created_or_updated_task_ids": [],
            "step_count": 0,
            "recompute_count": 0,
        }
        raw = await self.ainvoke(
            initial_state,
            {"configurable": {"thread_id": thread_id}},
            trace_ctx=trace_ctx,
        )
        return self._extract_outcome(raw)

    async def resume(
        self,
        *,
        thread_id: str,
        trace_id: str,
        human_input: str,
        trace_ctx: Optional[TraceContext] = None,
    ) -> dict[str, Any]:
        # Bind current trace_id into active traces; update trace_id in state via Command(resume=..., update=...)
        compiled = await self._get_compiled()
        if trace_ctx is not None:
            self._active_traces[trace_id] = trace_ctx
        try:
            raw = await compiled.ainvoke(
                Command(resume=human_input, update={"trace_id": trace_id}),
                config={"configurable": {"thread_id": thread_id}},
            )
            return self._extract_outcome(raw)
        finally:
            self._active_traces.pop(trace_id, None)
            self._active_breakers.pop(trace_id, None)


agent_graph = ChronoAgentGraph()

__all__ = [
    "AgentState",
    "ChronoAgentGraph",
    "agent_graph",
    "close_checkpointer",
    "init_checkpointer",
]
