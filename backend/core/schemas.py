"""跨模块共享的数据契约；不依赖数据库或具体 SDK。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional, TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from backend.core.database import TaskItem


class ChannelType(str, Enum):
    WECHAT_CLAW = "wechat_claw"
    DINGTALK = "dingtalk"
    FEISHU = "feishu"
    TELEGRAM = "telegram"


class TaskType(str, Enum):
    SCHEDULE = "schedule"
    MEMO_DDL = "memo_ddl"


class TaskStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class IntentType(str, Enum):
    CREATE_SCHEDULE = "create_schedule"
    CREATE_MEMO_DDL = "create_memo_ddl"
    MODIFY_TASK = "modify_task"
    COMPLETE_TASK = "complete_task"
    CANCEL_TASK = "cancel_task"
    QUERY_PENDING = "query_pending"
    UNKNOWN = "unknown"


class MediaAttachment(BaseModel):
    media_type: Literal["image", "audio", "document", "video", "other"]
    file_name: Optional[str] = None
    mime_type: Optional[str] = None
    file_size: Optional[int] = None
    platform_media_id: Optional[str] = None
    local_path: Optional[str] = None
    url: Optional[str] = None
    transcript_or_text: Optional[str] = None


class UnifiedIncomingMessage(BaseModel):
    channel: ChannelType
    sender_id: str
    message_id: str
    text: str
    reply_to_msg_id: Optional[str] = None
    context_token: Optional[str] = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    attachments: list[MediaAttachment] = Field(default_factory=list)


class NLUResult(BaseModel):
    intent: IntentType = IntentType.UNKNOWN
    clarification: Optional[str] = None
    time_expression: Optional[str] = None
    title: Optional[str] = None
    description: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    deadline: Optional[datetime] = None
    rrule_str: Optional[str] = None
    remind_advance_minutes: Optional[list[int]] = None
    snooze_minutes: Optional[int] = None


class BaseChannelAdapter(ABC):
    # 必须允许第三方适配器直接赋值，与 DeepSeek 冻结契约一致。
    is_running: bool = False

    @abstractmethod
    async def start(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def stop(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def send_text(self, recipient_id: str, text: str,
                        context_token: Optional[str] = None) -> Optional[str]:
        raise NotImplementedError


class CalendarBusySlot(BaseModel):
    provider: str
    uid: str
    title: str = ""
    start_time: datetime
    end_time: datetime
    is_all_day: bool = False
    movable: bool = False
    status: str = "confirmed"


class CalendarEventRecord(BaseModel):
    provider: str
    uid: str
    title: str
    description: Optional[str] = None
    start_time: datetime
    end_time: datetime
    status: str = "confirmed"
    task_id: Optional[int] = None
    rrule_str: Optional[str] = None


class BaseCalendarProvider(ABC):
    @abstractmethod
    async def create_event(self, task: TaskItem) -> Optional[str]:
        raise NotImplementedError

    @abstractmethod
    async def update_event(self, task: TaskItem) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def delete_event(self, cal_event_uid: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str]:
        raise NotImplementedError

    async def list_events(self, start: datetime, end: datetime) -> list[CalendarEventRecord]:
        return []

    async def get_freebusy(self, start: datetime, end: datetime) -> list[CalendarBusySlot]:
        events = await self.list_events(start, end)
        slots: list[CalendarBusySlot] = []
        for ev in events:
            if (ev.status or "").lower() == "cancelled":
                continue
            slots.append(
                CalendarBusySlot(
                    provider=ev.provider,
                    uid=ev.uid,
                    title=ev.title,
                    start_time=ev.start_time,
                    end_time=ev.end_time,
                    is_all_day=False,
                    movable=False,
                    status=ev.status,
                )
            )
        return slots


class SolverBlockSpec(BaseModel):
    block_id: str
    title: str
    duration_minutes: int = Field(gt=0)
    earliest_start: Optional[datetime] = None
    deadline: Optional[datetime] = None
    task_type: Literal["schedule", "memo_ddl"] = "memo_ddl"
    priority: int = Field(default=5, ge=1, le=10)
    focus_level: int = Field(default=2, ge=1, le=3)
    depends_on: list[str] = Field(default_factory=list)
    category: str = "general"
    splittable: bool = True
    chunk_minutes: int = Field(default=120, ge=30, le=240)
    existing_task_id: Optional[int] = None
    movable: bool = True


class SchedulingProblemSpec(BaseModel):
    window_start: datetime
    window_end: datetime
    sleep_start_hour: int = Field(default=23, ge=0, le=23)
    sleep_end_hour: int = Field(default=7, ge=0, le=23)
    allow_sleep_override: bool = False
    tasks: list[SolverBlockSpec] = Field(default_factory=list)
    fixed_busy_slots: list[CalendarBusySlot] = Field(default_factory=list)
    slot_energy_weights: dict[int, float] = Field(default_factory=dict)


class ScheduledPlacement(BaseModel):
    block_id: str
    source_task_key: str
    title: str
    start_time: datetime
    end_time: datetime
    duration_minutes: int
    priority: int
    focus_level: int
    existing_task_id: Optional[int] = None
    moved_from_original: bool = False


class ConflictAttribution(BaseModel):
    deficit_minutes: int
    total_required_minutes: int
    total_available_minutes: int
    minimal_conflict_set: list[str]
    tradeoff_options: list[dict[str, Any]]


class SolverResult(BaseModel):
    status: Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "ERROR"]
    solve_time_ms: float
    placements: list[ScheduledPlacement] = Field(default_factory=list)
    objective_value: Optional[float] = None
    conflict: Optional[ConflictAttribution] = None
    error_message: Optional[str] = None


class ToolTier(str, Enum):
    READ_ONLY = "read_only"
    SAFE_WRITE = "safe_write"
    DESTRUCTIVE_OR_EXTERNAL = "destructive_or_external"


class TaskEventType(str, Enum):
    CREATED = "created"
    RESCHEDULED = "rescheduled"
    DEFERRED = "deferred"
    COMPLETED = "completed"
    OVERDUE_COMPLETED = "overdue_completed"
    CANCELLED = "cancelled"
    DRAFT_REJECTED = "draft_rejected"
    MICRO_STEP_TRIGGERED = "micro_step_triggered"


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class RoutingPath(str, Enum):
    FAST = "fast"
    SLOW = "slow"


class LLMCallMetrics(BaseModel):
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class AnonymizedSlotOffer(BaseModel):
    slot_id: str
    start_time: datetime
    end_time: datetime
    preference_score: float
    relaxation_tier: int = 0
