"""自然语言业务入口：持久化任务、同步日历、安排提醒并绑定回复。"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta
import logging
import time
from typing import Any, Awaitable, Callable, Optional
import uuid
from zoneinfo import ZoneInfo

from backend.agent.memory import memory_manager
from backend.agent.router import dual_router
from backend.agent.tracer import agent_tracer
from backend.core.config_manager import config_manager
from backend.core.database import as_naive_datetime, get_db_file
from backend.core.nlu_engine import nlu_engine
from backend.core.repository import repo
from backend.core.schemas import (
    ChannelType,
    IntentType,
    RoutingPath,
    TaskEventType,
    UnifiedIncomingMessage,
)

logger = logging.getLogger(__name__)
HINT = "💡 你可以随时【引用】本条消息回复‘推迟半小时’、‘改到明天3点’或‘已完成’，或在任意渠道直接发送‘#编号 推迟半小时’来跨端调整。"
_RECIPIENTS_KEY = "_scheduler_channel_recipients"
_MAX_SESSION_LOCKS = 4096

ReplySink = Callable[..., Awaitable[Optional[str]]]


class Orchestrator:
    def __init__(self) -> None:
        # 按 (channel, sender_id) 隔离会话锁，不同用户/渠道并发处理互不阻塞。
        self._locks_guard = asyncio.Lock()
        self._session_locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()
        self._seen: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._last_trace_ids: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._recipients_lock = asyncio.Lock()
        self._recipients_cache: Optional[dict[str, str]] = None
        self._recipients_cache_db: Optional[str] = None

    async def _get_session_lock(self, session_key: tuple[str, str]) -> asyncio.Lock:
        async with self._locks_guard:
            lock = self._session_locks.get(session_key)
            if lock is not None:
                self._session_locks.move_to_end(session_key)
                return lock
            lock = asyncio.Lock()
            self._session_locks[session_key] = lock
            if len(self._session_locks) > _MAX_SESSION_LOCKS:
                for old_key, old_lock in list(self._session_locks.items()):
                    if old_key == session_key:
                        continue
                    if not old_lock.locked():
                        self._session_locks.pop(old_key, None)
                    if len(self._session_locks) <= _MAX_SESSION_LOCKS:
                        break
            return lock

    def _remember_trace_id(self, session_key: tuple[str, str], trace_id: str) -> None:
        if session_key in self._last_trace_ids:
            self._last_trace_ids.move_to_end(session_key)
        self._last_trace_ids[session_key] = trace_id
        while len(self._last_trace_ids) > _MAX_SESSION_LOCKS:
            self._last_trace_ids.popitem(last=False)

    def get_last_trace_id(self, channel: str, sender_id: str) -> Optional[str]:
        ch = str(getattr(channel, "value", channel) or "web")
        sid = str(sender_id or "default")
        tid = self._last_trace_ids.get((ch, sid))
        if tid:
            return tid
        return agent_tracer.get_last_trace_id(ch, sid)

    def _local(self, value: datetime) -> datetime:
        tz = ZoneInfo(config_manager.get("timezone", "Asia/Shanghai"))
        return value.replace(tzinfo=tz) if value.tzinfo is None else value.astimezone(tz)

    async def _record_channel_recipient(self, channel_val: str, sender_id: str) -> dict[str, str]:
        """记录用户在各 IM 渠道的活跃账号 ID，用于跨渠道同步卡片与跨端提醒投递。"""
        async with self._recipients_lock:
            current_db = str(get_db_file())
            if self._recipients_cache is None or self._recipients_cache_db != current_db:
                all_cfgs = await repo.get_all_configs()
                raw_map = all_cfgs.get(_RECIPIENTS_KEY)
                self._recipients_cache = dict(raw_map) if isinstance(raw_map, dict) else {}
                self._recipients_cache_db = current_db
            mapping = self._recipients_cache
            if sender_id and sender_id not in ("web-simulator", "default"):
                if mapping.get(channel_val) != sender_id:
                    mapping[channel_val] = sender_id
                    await repo.update_configs({_RECIPIENTS_KEY: mapping})
            return mapping

    async def _find_task_by_target(self, target_str: str):
        """支持免引用跨端操作：按 '#12' 编号或事项标题关键词查找待办任务。"""
        raw = (target_str or "").strip(" ，。！？!?")
        if not raw:
            return None
        if raw.startswith("#") and raw[1:].isdigit():
            return await repo.get_task(int(raw[1:]))
        if raw.isdigit():
            return await repo.get_task(int(raw))
        pending = await repo.list_tasks(status="pending")
        matches = [t for t in pending if t.title == raw]
        if not matches:
            matches = [t for t in pending if raw in (t.title or "") or (t.title or "") in raw]
        if len(matches) > 1:
            raise ValueError("匹配到多个同名或相似任务，请引用具体任务或使用 #编号")
        return matches[0] if matches else None

    @staticmethod
    def _infer_fast_event_type(task: Any, msg: UnifiedIncomingMessage, nlu_preview: Any) -> tuple[TaskEventType, int]:
        status = str(getattr(task, "status", "pending") or "pending").lower()
        if status == "completed":
            ref_dt = as_naive_datetime(getattr(task, "deadline", None) or getattr(task, "start_time", None))
            if ref_dt is not None and ref_dt < datetime.now():
                return TaskEventType.OVERDUE_COMPLETED, 0
            return TaskEventType.COMPLETED, 0
        if status == "cancelled":
            return TaskEventType.CANCELLED, 0
        if msg.reply_to_msg_id or (nlu_preview is not None and getattr(nlu_preview, "intent", None) == IntentType.MODIFY_TASK):
            snooze = int(getattr(nlu_preview, "snooze_minutes", 0) or 0) if nlu_preview is not None else 0
            if snooze > 0:
                return TaskEventType.DEFERRED, snooze
            return TaskEventType.RESCHEDULED, 0
        return TaskEventType.CREATED, 0

    async def handle_message(
        self,
        msg: UnifiedIncomingMessage,
        reply_sink: Optional[ReplySink] = None,
    ) -> Optional[str]:
        session_key = (msg.channel.value, msg.sender_id)
        key = (msg.channel.value, msg.sender_id, msg.message_id)
        session_lock = await self._get_session_lock(session_key)

        async with session_lock:
            if msg.context_token:
                await repo.save_context_token(msg.channel.value, msg.sender_id, msg.context_token)
            await self._record_channel_recipient(msg.channel.value, msg.sender_id)
            if msg.message_id and key in self._seen:
                return self._seen[key]

            decision = await dual_router.route(msg)
            trace_ctx = agent_tracer.start_trace(
                channel=msg.channel.value,
                sender_id=msg.sender_id,
                user_input=msg.text,
                path=decision.path.value,
                thread_id=decision.thread_id,
            )
            self._remember_trace_id(session_key, trace_ctx.trace_id)

            task = None
            interrupted = False
            thread_id = decision.thread_id
            committed_task_ids: list[int] = []
            trace_status = "completed"

            if decision.path == RoutingPath.FAST:
                fast_started = time.perf_counter()
                try:
                    text, task = await self._process(msg)
                except ValueError as exc:
                    text, task = f"无法保存：{exc}。请补充或修正任务信息。", None
                except Exception:
                    logger.exception("消息处理失败 channel=%s message=%s", msg.channel.value, msg.message_id)
                    text, task = "处理时遇到错误，请先查询待办列表确认是否已保存，再重试。", None
                fast_ms = (time.perf_counter() - fast_started) * 1000.0
                agent_tracer.record_node(
                    trace_ctx,
                    "fast_path_nlu",
                    fast_ms,
                    {"reason": decision.reason, "router_ms": decision.latency_ms},
                )
                if task is not None:
                    try:
                        evt_type, defer_mins = self._infer_fast_event_type(task, msg, decision.nlu_preview)
                        start_dt = as_naive_datetime(getattr(task, "start_time", None))
                        end_dt = as_naive_datetime(getattr(task, "end_time", None))
                        dl_dt = as_naive_datetime(getattr(task, "deadline", None))
                        planned_mins = (
                            max(1, int((end_dt - start_dt).total_seconds() // 60))
                            if (start_dt is not None and end_dt is not None and end_dt > start_dt)
                            else None
                        )
                        ref_dt = start_dt or dl_dt
                        await memory_manager.record_event(
                            task.id,
                            evt_type,
                            sender_id=msg.sender_id,
                            planned_minutes=planned_mins,
                            defer_minutes=defer_mins,
                            scheduled_hour=ref_dt.hour if ref_dt is not None else None,
                            payload={"channel": msg.channel.value, "path": "fast"},
                        )
                    except Exception:
                        logger.debug("Fast Path 记录 task_events 失败（已忽略）", exc_info=True)
            else:
                from backend.agent.graph import agent_graph

                thread_id = thread_id or f"hitl-{uuid.uuid4().hex[:16]}"
                trace_ctx.thread_id = thread_id
                try:
                    if decision.resume_hitl:
                        outcome = await agent_graph.resume(
                            thread_id=thread_id,
                            trace_id=trace_ctx.trace_id,
                            human_input=msg.text,
                            trace_ctx=trace_ctx,
                        )
                    else:
                        outcome = await agent_graph.invoke_new(
                            thread_id=thread_id,
                            trace_id=trace_ctx.trace_id,
                            channel=msg.channel.value,
                            sender_id=msg.sender_id,
                            user_text=msg.text,
                            reply_to_msg_id=msg.reply_to_msg_id,
                            trace_ctx=trace_ctx,
                        )
                    text = str(outcome.get("reply") or "").strip() or "已处理完成。"
                    interrupted = bool(outcome.get("interrupted"))
                    committed_task_ids = list(outcome.get("created_or_updated_task_ids") or [])
                    if interrupted:
                        trace_status = "interrupted"
                        await repo.upsert_hitl_binding(
                            thread_id=thread_id,
                            channel=msg.channel.value,
                            sender_id=msg.sender_id,
                            calendar_snapshot_hash=str(outcome.get("calendar_snapshot_hash") or ""),
                            window_start=as_naive_datetime(outcome.get("window_start")),
                            window_end=as_naive_datetime(outcome.get("window_end")),
                            draft_summary=text[:500],
                            status="waiting",
                        )
                    else:
                        if outcome.get("error"):
                            trace_status = "blocked" if "injection" in str(outcome.get("error")) else "error"
                        if committed_task_ids:
                            task = await repo.get_task(committed_task_ids[0])
                except Exception:
                    logger.exception("Slow Path 处理失败 channel=%s message=%s", msg.channel.value, msg.message_id)
                    text = "智能规划处理时遇到异常，请稍后重试或拆分为单条任务。"
                    trace_status = "error"

            try:
                await agent_tracer.finish_trace(trace_ctx, status=trace_status)
            except Exception:
                logger.debug("AgentTracer finish_trace 失败（已忽略）", exc_info=True)

            # 即使渠道离线，仍返回文案供网页模拟接口展示（仅在当前发起渠道回复，不跨渠道群发）
            try:
                if reply_sink is not None:
                    sent_id = await reply_sink(
                        msg.channel, msg.sender_id, text, context_token=msg.context_token
                    )
                else:
                    from backend.channels.manager import channel_manager

                    sent_id = await channel_manager.send_message(
                        msg.channel, msg.sender_id, text, context_token=msg.context_token
                    )
                if sent_id:
                    if interrupted and thread_id:
                        await repo.update_hitl_binding_status(
                            thread_id, "waiting", platform_msg_id=str(sent_id)
                        )
                    elif task is not None and task.id is not None:
                        await repo.bind_message_to_task(msg.channel.value, str(sent_id), task.id)
            except Exception:
                logger.exception("回复发送或引用绑定失败 message=%s", msg.message_id)
            if msg.message_id:
                self._seen[key] = text
                if len(self._seen) > 2048:
                    self._seen.popitem(last=False)
            return text

    async def _process(self, msg):
        from backend.calendars.manager import calendar_manager
        from backend.core.scheduler import scheduler_manager

        task = None
        if msg.reply_to_msg_id:
            task = await repo.get_task_by_msg_id(msg.channel.value, msg.reply_to_msg_id)
            if task is None:
                return "未找到这条引用对应的任务，请引用机器人发出的任务确认或提醒消息。", None
        reference = (task.deadline or task.start_time) if task else None
        result = await nlu_engine.parse(
            msg.text, has_reply=task is not None,
            reference_time=self._local(reference) if reference else None,
        )
        if result.clarification:
            return result.clarification, task
        if result.intent == IntentType.QUERY_PENDING:
            return await self._pending(msg), None
        # 免引用跨端匹配：当未引用消息但表达了修改/完成/取消意图且带有 #编号 或 事项名称 时，在全局待办池中查找目标任务
        if task is None and result.intent in (IntentType.MODIFY_TASK, IntentType.COMPLETE_TASK, IntentType.CANCEL_TASK) and result.title:
            task = await self._find_task_by_target(result.title)
            if task is None:
                return f"未找到匹配的待办事项「{result.title}」，你可以先发送‘我还有什么事没做’查看任务 #编号。", None
            result.title = None
        if task is not None:
            if result.intent in (IntentType.COMPLETE_TASK, IntentType.CANCEL_TASK):
                status = "completed" if result.intent == IntentType.COMPLETE_TASK else "cancelled"
                updated = await repo.update_task(task.id, {"status": status})
                if updated is None:
                    return "任务已不存在。", None
                await scheduler_manager.remove_task_jobs(task.id)
                remote_ok = True
                if task.cal_event_uid:
                    remote_ok = await calendar_manager.sync_delete_event(task.cal_event_uid)
                label = "已完成" if status == "completed" else "已取消"
                suffix = "\n远端日历删除失败，请稍后重试。" if not remote_ok else ""
                return f"✅ {label}：{task.title}{suffix}", updated
            # 在引用回复上下文中，若模型将“截止时间是11-07 11:52”等时间补充识别为了新建意图，自动归一为修改当前被引用任务
            if result.intent in (IntentType.CREATE_SCHEDULE, IntentType.CREATE_MEMO_DDL) and (
                result.deadline or result.start_time or result.end_time or result.snooze_minutes or result.remind_advance_minutes or result.rrule_str
            ):
                result.intent = IntentType.MODIFY_TASK
                result.title = None
            if result.intent != IntentType.MODIFY_TASK:
                return "请引用任务回复‘推迟半小时’、‘改到明天下午3点’、‘截止时间是11-07 11:52’、‘已完成’或‘取消’。", task
            if task.status != "pending":
                return "这项任务已经完成或取消，无法继续改期，请新建任务。", task
            updates = {}
            is_ddl = task.task_type == "memo_ddl"
            field = "deadline" if is_ddl else "start_time"
            old_time = getattr(task, field)
            if result.time_expression:
                from backend.core.temporal import parse_datetime
                resolved = parse_datetime(
                    result.time_expression, nlu_engine._now(),
                    reference=self._local(old_time) if old_time else None,
                )
                if resolved is None:
                    return "未能确定新的日期和时刻，请补充完整时间。", task
                result.start_time = result.deadline = resolved
            new_dt = (result.deadline or result.end_time or result.start_time) if is_ddl else (result.start_time or result.deadline or result.end_time)
            if result.snooze_minutes is not None:
                if result.snooze_minutes <= 0 or old_time is None:
                    return "请提供有效的推迟时长或新的具体时间。", task
                updates[field] = self._local(old_time) + timedelta(minutes=result.snooze_minutes)
            elif new_dt is not None:
                updates[field] = self._local(new_dt)
            if result.title and any(k in msg.text for k in ("改名", "标题", "名称改为", "改成")):
                updates["title"] = result.title
            if result.description is not None:
                updates["description"] = result.description
            if result.rrule_str is not None:
                updates["rrule_str"] = result.rrule_str
            if result.remind_advance_minutes is not None:
                updates["remind_advance_minutes"] = result.remind_advance_minutes
            if not is_ddl:
                if result.end_time:
                    updates["end_time"] = self._local(result.end_time)
                elif field in updates and old_time and task.end_time:
                    updates["end_time"] = updates[field] + (self._local(task.end_time) - self._local(old_time))
            if not updates:
                return "请说明要改到的时间或提前提醒分钟数。", task
            self._validate(updates, task)
            self._storage_times(updates)
            task = await repo.update_task(task.id, updates)
            if task is None:
                return "任务已不存在。", None
            remote_ok = await calendar_manager.sync_update_event(task) if task.cal_event_uid else True
            await scheduler_manager.reschedule_task_jobs(task)
            suffix = "\n远端日历更新失败，本地改期已保存。" if not remote_ok else ""
            return f"📅 已更新：{task.title}\n时间：{self._local(getattr(task, field)):%Y-%m-%d %H:%M}{suffix}\n{HINT}", task
        if result.intent not in (IntentType.CREATE_SCHEDULE, IntentType.CREATE_MEMO_DDL):
            return "你可以说‘提醒我30分钟后拿快递’，或告诉我事项及截止时间。修改已有任务时请先引用对应消息。", None
        is_ddl = result.intent == IntentType.CREATE_MEMO_DDL
        if is_ddl:
            when = result.deadline or result.end_time or result.start_time
            result.deadline = when
            result.start_time = None
            result.end_time = None
        else:
            when = result.start_time or result.deadline or result.end_time
            result.start_time = when
            result.deadline = None
            if result.end_time is not None and when is not None and self._local(result.end_time) <= self._local(when):
                result.end_time = None
        if when is None or not result.title or not result.title.strip():
            return "请补充事项名称和具体时间（备忘录请说明截止时间）。", None
        data = {
            "task_type": "memo_ddl" if is_ddl else "schedule", "title": result.title.strip(),
            "description": result.description, "start_time": result.start_time,
            "end_time": result.end_time, "deadline": result.deadline,
            "rrule_str": result.rrule_str, "status": "pending",
            "remind_advance_minutes": result.remind_advance_minutes or config_manager.get(
                "default_ddl_advances" if is_ddl else "default_schedule_remind_minutes"),
            "source_channel": msg.channel.value, "sender_id": msg.sender_id,
        }
        for field in ("start_time", "end_time", "deadline"):
            if data[field] is not None:
                data[field] = self._local(data[field])
        self._validate(data)
        self._storage_times(data)
        task = await repo.create_task(data)
        uid = await calendar_manager.sync_create_event(task)
        if uid:
            task = await repo.update_task(task.id, {"cal_event_uid": uid}) or task
        await scheduler_manager.schedule_task_jobs(task)
        label = "截止" if is_ddl else "时间"
        rrule_info = f"\n重复：{task.rrule_str}" if task.rrule_str else ""
        return f"✅ 已记录：{task.title}\n{label}：{self._local(when):%Y-%m-%d %H:%M}{rrule_info}\n{HINT}", task

    def _storage_times(self, data):
        # Repository 使用本地 naive datetime；显式按配置时区剥离，
        # 避免部署机器为 UTC 时由仓库隐式转换造成提醒偏移。
        for field in ("start_time", "end_time", "deadline"):
            if data.get(field) is not None:
                data[field] = self._local(data[field]).replace(tzinfo=None)

    def _validate(self, data, task=None):
        def value(key):
            return data.get(key, getattr(task, key, None))
        start, end = value("start_time"), value("end_time")
        if start and end and self._local(end) <= self._local(start):
            # 若 LLM 将单时间点日程的 end_time 填成与 start_time 相同或更早，自动清空冗余 end_time，不阻断用户保存
            data["end_time"] = None
        advances = value("remind_advance_minutes")
        if advances is not None and any(type(v) is not int or v < 0 for v in advances):
            raise ValueError("提醒提前量必须为非负整数")
        if value("rrule_str"):
            from dateutil.rrule import rrulestr
            rrulestr(value("rrule_str"), dtstart=self._local(start or value("deadline")))

    async def _pending(self, msg) -> str:
        # 个人秘书全渠道共享待办池（微信/飞书/钉钉/Telegram/网页互通）
        tasks = await repo.list_tasks(status="pending")
        if not tasks:
            return "🎉 当前没有未完成事项。"
        now = datetime.now(ZoneInfo(config_manager.get("timezone", "Asia/Shanghai")))
        groups = [[], [], []]
        tasks.sort(key=lambda t: self._local(t.deadline or t.start_time) if t.deadline or t.start_time
                   else datetime.max.replace(tzinfo=now.tzinfo))
        for task in tasks:
            when = task.deadline or task.start_time
            if when is None:
                groups[2].append(f"• [#{task.id}] {task.title}（尚未设置时间）")
                continue
            when = self._local(when)
            hours = (when - now).total_seconds() / 3600
            remaining = f"逾期 {-hours:.1f} 小时" if hours < 0 else (
                f"剩余 {hours:.1f} 小时" if hours < 72 else f"剩余 {hours / 24:.1f} 天")
            index = 0 if hours <= 24 else (1 if hours <= 72 else 2)
            groups[index].append(f"• [#{task.id}] {task.title} — {when:%m-%d %H:%M}（{remaining}）")
        headings = ("🔴 24小时内紧急事项（含逾期）", "🟡 3天内事项", "🟢 远期备忘与日程")
        body = "📋 未完成事项\n\n" + "\n\n".join(
            heading + "\n" + "\n".join(items) for heading, items in zip(headings, groups) if items)
        return f"{body}\n\n💡 跨端提示：直接发送“#编号 推迟半小时”或“把事项名已完成”即可免引用修改。"


orchestrator = Orchestrator()
