"""Best-effort bidirectional calendar manager with merged freebusy and outbox durability."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from dateutil.rrule import rrulestr

from backend.calendars.caldav_provider import CalDAVProvider
from backend.calendars.google_provider import GoogleCalendarProvider
from backend.core.config_manager import config_manager
from backend.core.database import TaskItem, as_naive_datetime
from backend.core.repository import repo
from backend.core.schemas import CalendarBusySlot, CalendarEventRecord

logger = logging.getLogger(__name__)


class CalendarManager:
    def __init__(self, config_manager=config_manager, repository=None):
        self.config_manager = config_manager
        self._repo = repository

    def _get_repo(self):
        return self._repo if self._repo is not None else repo

    def _providers(self, config: dict[str, Any]) -> dict[str, Any]:
        providers: dict[str, Any] = {}
        if config.get("caldav_enabled", False):
            providers["caldav"] = CalDAVProvider(config)
        if config.get("google_calendar_enabled", False):
            providers["google"] = GoogleCalendarProvider(config)
        return providers

    @staticmethod
    def _decode(value: str, providers: dict[str, Any]) -> dict[str, str]:
        if value.startswith("chrono-cal-v1:"):
            data = json.loads(value[len("chrono-cal-v1:"):])
            if not isinstance(data, dict) or any(
                key not in ("caldav", "google") or not isinstance(uid, str) or not uid
                for key, uid in data.items()
            ):
                raise ValueError("无效的日历事件标识映射")
            return data
        # Compatibility with a pre-existing single-provider installation.
        if len(providers) == 1:
            return {next(iter(providers)): value}
        raise ValueError("无法确定旧日历标识所属平台，请仅启用其原始日历平台")

    @staticmethod
    def _decode_uid_map(value: str | None) -> dict[str, str]:
        if not value:
            return {}
        if value.startswith("chrono-cal-v1:"):
            try:
                data = json.loads(value[len("chrono-cal-v1:"):])
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items() if k and v}
            except (ValueError, TypeError):
                return {}
        return {"*": str(value)}

    @staticmethod
    def _serialize_task_payload(task: TaskItem) -> dict[str, Any]:
        return {
            "id": getattr(task, "id", None),
            "task_type": getattr(task, "task_type", "schedule"),
            "title": getattr(task, "title", ""),
            "description": getattr(task, "description", None),
            "start_time": task.start_time.isoformat() if getattr(task, "start_time", None) else None,
            "end_time": task.end_time.isoformat() if getattr(task, "end_time", None) else None,
            "deadline": task.deadline.isoformat() if getattr(task, "deadline", None) else None,
            "rrule_str": getattr(task, "rrule_str", None),
            "remind_advance_minutes": list(getattr(task, "remind_advance_minutes", []) or []),
            "status": getattr(task, "status", "pending"),
            "source_channel": getattr(task, "source_channel", "web"),
            "sender_id": getattr(task, "sender_id", "default"),
            "cal_event_uid": getattr(task, "cal_event_uid", None),
            "created_at": task.created_at.isoformat() if getattr(task, "created_at", None) else None,
        }

    @staticmethod
    def _task_from_payload(payload: dict[str, Any]) -> TaskItem:
        task = TaskItem(
            id=payload.get("id"),
            task_type=payload.get("task_type") or "schedule",
            title=payload.get("title") or "未命名任务",
            description=payload.get("description"),
            start_time=as_naive_datetime(payload.get("start_time")),
            end_time=as_naive_datetime(payload.get("end_time")),
            deadline=as_naive_datetime(payload.get("deadline")),
            rrule_str=payload.get("rrule_str"),
            status=payload.get("status") or "pending",
            source_channel=payload.get("source_channel") or "web",
            sender_id=payload.get("sender_id") or "default",
            cal_event_uid=payload.get("cal_event_uid"),
        )
        if payload.get("created_at"):
            parsed_created = as_naive_datetime(payload.get("created_at"))
            if parsed_created is not None:
                task.created_at = parsed_created
        if "remind_advance_minutes" in payload:
            task.remind_advance_minutes = payload.get("remind_advance_minutes")
        return task

    async def _enqueue_outbox(
        self,
        *,
        task_id: int | None,
        provider: str,
        operation: str,
        payload: dict[str, Any],
        error: str,
    ) -> None:
        try:
            await self._get_repo().enqueue_calendar_outbox(
                task_id=task_id,
                provider=provider,
                operation=operation,
                payload=payload,
                error=error,
                delay_seconds=60,
                max_retries=5,
            )
        except Exception as exc:
            logger.warning(
                "Failed to enqueue calendar outbox: provider=%s op=%s error=%s",
                provider,
                operation,
                type(exc).__name__,
            )

    def _expand_local_schedule_tasks(
        self,
        tasks: list[TaskItem],
        start: datetime,
        end: datetime,
        tz_name: str,
    ) -> list[tuple[TaskItem, datetime, datetime]]:
        start_naive = as_naive_datetime(start) or start
        end_naive = as_naive_datetime(end) or end
        tz = ZoneInfo(tz_name)
        start_aware = start_naive.replace(tzinfo=tz)
        end_aware = end_naive.replace(tzinfo=tz)

        expanded: list[tuple[TaskItem, datetime, datetime]] = []
        for task in tasks:
            if (task.status or "").lower() != "pending":
                continue
            if (task.task_type or "").lower() != "schedule":
                continue
            base_start = as_naive_datetime(task.start_time)
            if base_start is None:
                continue
            base_end = as_naive_datetime(task.end_time)
            duration = (
                base_end - base_start
                if (base_end is not None and base_end > base_start)
                else timedelta(minutes=30)
            )
            if task.rrule_str:
                try:
                    dtstart_aware = base_start.replace(tzinfo=tz)
                    rule = rrulestr(task.rrule_str.strip(), dtstart=dtstart_aware)
                    search_from = start_aware - duration
                    occurrences = rule.between(search_from, end_aware, inc=True)
                    for occ in occurrences[:1000]:
                        occ_naive = (
                            occ.astimezone(tz).replace(tzinfo=None, microsecond=0)
                            if occ.tzinfo is not None
                            else occ.replace(microsecond=0)
                        )
                        occ_end = occ_naive + duration
                        if occ_end > start_naive and occ_naive < end_naive:
                            expanded.append((task, occ_naive, occ_end))
                    continue
                except Exception as exc:
                    logger.warning("RRULE expansion failed for task #%s: %s", task.id, exc)
            occ_end = base_start + duration
            if occ_end > start_naive and base_start < end_naive:
                expanded.append((task, base_start, occ_end))
        return expanded

    @staticmethod
    def _build_local_dedup_index(
        local_entries: list[tuple[TaskItem, datetime, datetime]],
    ) -> tuple[set[str], set[tuple[str, str]], set[tuple[str, datetime]], set[tuple[str, str, datetime]]]:
        non_rec_uids: set[str] = set()
        non_rec_provider_uids: set[tuple[str, str]] = set()
        rec_uid_starts: set[tuple[str, datetime]] = set()
        rec_provider_uid_starts: set[tuple[str, str, datetime]] = set()

        for task, occ_start, _ in local_entries:
            uid_map = CalendarManager._decode_uid_map(task.cal_event_uid)
            if not uid_map:
                continue
            is_rec = bool(task.rrule_str)
            for prov, remote_uid in uid_map.items():
                if is_rec:
                    rec_uid_starts.add((remote_uid, occ_start))
                    if prov != "*":
                        rec_provider_uid_starts.add((prov, remote_uid, occ_start))
                else:
                    non_rec_uids.add(remote_uid)
                    if prov != "*":
                        non_rec_provider_uids.add((prov, remote_uid))
        return non_rec_uids, non_rec_provider_uids, rec_uid_starts, rec_provider_uid_starts

    async def list_events(
        self,
        start: datetime,
        end: datetime,
        include_local: bool = True,
    ) -> list[CalendarEventRecord]:
        config = self.config_manager.get_all()
        tz_name = config.get("timezone", "Asia/Shanghai")
        providers = self._providers(config)

        remote_results: list[Any] = []
        if providers:
            remote_results = await asyncio.gather(
                *(provider.list_events(start, end) for provider in providers.values()),
                return_exceptions=True,
            )

        local_entries: list[tuple[TaskItem, datetime, datetime]] = []
        if include_local:
            pending = await self._get_repo().list_tasks(status="pending", task_type="schedule")
            local_entries = self._expand_local_schedule_tasks(pending, start, end, tz_name)

        records: list[CalendarEventRecord] = []
        for task, occ_start, occ_end in local_entries:
            base_uid = task.cal_event_uid or f"local-task-{task.id}"
            uid = f"{base_uid}#{occ_start.isoformat()}" if task.rrule_str else base_uid
            records.append(
                CalendarEventRecord(
                    provider="local",
                    uid=uid,
                    title=task.title,
                    description=task.description,
                    start_time=occ_start,
                    end_time=occ_end,
                    status=task.status or "pending",
                    task_id=task.id,
                    rrule_str=task.rrule_str,
                )
            )

        non_rec_uids, non_rec_prov_uids, rec_uid_starts, rec_prov_uid_starts = (
            self._build_local_dedup_index(local_entries)
        )
        seen_remote_keys: set[tuple[str, datetime] | str] = set()

        for name, res in zip(providers, remote_results):
            if isinstance(res, BaseException):
                if isinstance(res, asyncio.CancelledError):
                    raise res
                logger.warning("Calendar list_events failed: provider=%s error=%s", name, type(res).__name__)
                continue
            for ev in res or ():
                if (ev.status or "").lower() == "cancelled":
                    continue
                if ev.uid:
                    if (ev.provider, ev.uid) in non_rec_prov_uids or ev.uid in non_rec_uids:
                        continue
                    if (ev.provider, ev.uid, ev.start_time) in rec_prov_uid_starts or (
                        ev.uid,
                        ev.start_time,
                    ) in rec_uid_starts:
                        continue
                    dedup_key: tuple[str, datetime] | str = (
                        (ev.uid, ev.start_time) if ev.rrule_str else ev.uid
                    )
                    if dedup_key in seen_remote_keys:
                        continue
                    seen_remote_keys.add(dedup_key)
                records.append(ev)

        records.sort(key=lambda r: (r.start_time, r.end_time, r.provider, r.uid))
        return records

    async def get_freebusy(
        self,
        start: datetime,
        end: datetime,
        include_local: bool = True,
    ) -> list[CalendarBusySlot]:
        config = self.config_manager.get_all()
        tz_name = config.get("timezone", "Asia/Shanghai")
        providers = self._providers(config)

        remote_results: list[Any] = []
        if providers:
            remote_results = await asyncio.gather(
                *(provider.get_freebusy(start, end) for provider in providers.values()),
                return_exceptions=True,
            )

        local_entries: list[tuple[TaskItem, datetime, datetime]] = []
        if include_local:
            pending = await self._get_repo().list_tasks(status="pending", task_type="schedule")
            local_entries = self._expand_local_schedule_tasks(pending, start, end, tz_name)

        slots: list[CalendarBusySlot] = []
        for task, occ_start, occ_end in local_entries:
            base_uid = task.cal_event_uid or f"local-task-{task.id}"
            uid = f"{base_uid}#{occ_start.isoformat()}" if task.rrule_str else base_uid
            slots.append(
                CalendarBusySlot(
                    provider="local",
                    uid=uid,
                    title=task.title,
                    start_time=occ_start,
                    end_time=occ_end,
                    is_all_day=False,
                    movable=bool(getattr(task, "movable", True)),
                    status=task.status or "pending",
                )
            )

        non_rec_uids, non_rec_prov_uids, rec_uid_starts, rec_prov_uid_starts = (
            self._build_local_dedup_index(local_entries)
        )
        seen_remote: set[tuple[str, datetime, datetime]] = set()

        for name, res in zip(providers, remote_results):
            if isinstance(res, BaseException):
                if isinstance(res, asyncio.CancelledError):
                    raise res
                logger.warning("Calendar get_freebusy failed: provider=%s error=%s", name, type(res).__name__)
                continue
            for slot in res or ():
                if (slot.status or "").lower() == "cancelled":
                    continue
                if slot.uid:
                    if (slot.provider, slot.uid) in non_rec_prov_uids or slot.uid in non_rec_uids:
                        continue
                    if (slot.provider, slot.uid, slot.start_time) in rec_prov_uid_starts or (
                        slot.uid,
                        slot.start_time,
                    ) in rec_uid_starts:
                        continue
                    key = (slot.uid, slot.start_time, slot.end_time)
                    if key in seen_remote:
                        continue
                    seen_remote.add(key)
                if slot.movable:
                    slot = slot.model_copy(update={"movable": False})
                slots.append(slot)

        slots.sort(key=lambda s: (s.start_time, s.end_time, s.provider, s.uid))
        return slots

    async def compute_snapshot_hash(self, start: datetime, end: datetime) -> str:
        slots = await self.get_freebusy(start, end, include_local=True)
        canonical = [
            [
                slot.provider,
                slot.uid,
                slot.title,
                slot.start_time.isoformat(),
                slot.end_time.isoformat(),
                slot.is_all_day,
                slot.movable,
                slot.status,
            ]
            for slot in slots
        ]
        canonical.sort()
        serialized = json.dumps(canonical, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    async def sync_create_event(self, task: TaskItem) -> str | None:
        providers = self._providers(self.config_manager.get_all())
        if not providers:
            return None
        results = await asyncio.gather(
            *(provider.create_event(task) for provider in providers.values()),
            return_exceptions=True,
        )
        identifiers = {}
        payload = self._serialize_task_payload(task)
        for name, result in zip(providers, results):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                logger.warning("Calendar create failed: provider=%s error=%s", name, type(result).__name__)
                await self._enqueue_outbox(
                    task_id=getattr(task, "id", None),
                    provider=name,
                    operation="create",
                    payload=payload,
                    error=f"{type(result).__name__}: {result}",
                )
            elif result:
                identifiers[name] = str(result)
            else:
                await self._enqueue_outbox(
                    task_id=getattr(task, "id", None),
                    provider=name,
                    operation="create",
                    payload=payload,
                    error="create_event returned empty identifier",
                )
        return "chrono-cal-v1:" + json.dumps(identifiers, separators=(",", ":")) if identifiers else None

    async def sync_update_event(self, task: TaskItem) -> bool:
        providers = self._providers(self.config_manager.get_all())
        if not task.cal_event_uid:
            return not providers
        try:
            identifiers = self._decode(task.cal_event_uid, providers)
        except (ValueError, TypeError):
            logger.warning("Calendar update skipped: invalid or ambiguous event identifier")
            return False
        success = True
        base_payload = self._serialize_task_payload(task)
        for name, uid in identifiers.items():
            provider = providers.get(name)
            if provider is None:
                success = False
                continue
            try:
                # Do not mutate the repository's task object or leak a Google ID
                # to CalDAV when both providers are enabled.
                local = copy.copy(task)
                local.cal_event_uid = uid
                updated = bool(await provider.update_event(local))
                if not updated:
                    await self._enqueue_outbox(
                        task_id=getattr(task, "id", None),
                        provider=name,
                        operation="update",
                        payload={**base_payload, "cal_event_uid": uid},
                        error="update_event returned False",
                    )
                success = updated and success
            except Exception as exc:
                logger.warning("Calendar update failed: provider=%s error=%s", name, type(exc).__name__)
                await self._enqueue_outbox(
                    task_id=getattr(task, "id", None),
                    provider=name,
                    operation="update",
                    payload={**base_payload, "cal_event_uid": uid},
                    error=f"{type(exc).__name__}: {exc}",
                )
                success = False
        return success

    async def sync_delete_event(self, cal_event_uid: str, *, task_id: int | None = None) -> bool:
        if not cal_event_uid:
            return True
        providers = self._providers(self.config_manager.get_all())
        try:
            identifiers = self._decode(cal_event_uid, providers)
        except (ValueError, TypeError):
            logger.warning("Calendar delete skipped: invalid or ambiguous event identifier")
            return False
        success = True
        for name, uid in identifiers.items():
            provider = providers.get(name)
            if provider is None:
                success = False
                continue
            try:
                deleted = bool(await provider.delete_event(uid))
                if not deleted:
                    await self._enqueue_outbox(
                        task_id=task_id,
                        provider=name,
                        operation="delete",
                        payload={"cal_event_uid": uid},
                        error="delete_event returned False",
                    )
                success = deleted and success
            except Exception as exc:
                logger.warning("Calendar delete failed: provider=%s error=%s", name, type(exc).__name__)
                await self._enqueue_outbox(
                    task_id=task_id,
                    provider=name,
                    operation="delete",
                    payload={"cal_event_uid": uid},
                    error=f"{type(exc).__name__}: {exc}",
                )
                success = False
        return success

    async def flush_outbox(
        self,
        now: datetime | None = None,
        limit: int = 50,
    ) -> dict[str, int]:
        stats = {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "dead_letter": 0,
            "skipped": 0,
        }
        repository = self._get_repo()
        due_items = await repository.list_due_calendar_outbox(now=now, limit=limit)
        if not due_items:
            return stats

        providers = self._providers(self.config_manager.get_all())
        for item in due_items:
            stats["processed"] += 1
            provider = providers.get(item.provider)
            if provider is None:
                stats["skipped"] += 1
                continue

            try:
                payload = json.loads(item.payload_json or "{}")
                if not isinstance(payload, dict):
                    payload = {}
            except (ValueError, TypeError):
                payload = {}

            try:
                op = (item.operation or "").lower()
                if op == "create":
                    task = (
                        await repository.get_task(item.task_id)
                        if item.task_id is not None
                        else None
                    )
                    if task is None:
                        task = self._task_from_payload(payload)
                    new_uid = await provider.create_event(task)
                    if not new_uid:
                        raise RuntimeError("create_event returned empty identifier")
                    if item.task_id is not None:
                        existing = await repository.get_task(item.task_id)
                        if existing is not None:
                            uid_map = self._decode_uid_map(existing.cal_event_uid)
                            uid_map.pop("*", None)
                            uid_map[item.provider] = str(new_uid)
                            encoded = "chrono-cal-v1:" + json.dumps(
                                uid_map, separators=(",", ":")
                            )
                            await repository.update_task(item.task_id, {"cal_event_uid": encoded})
                elif op == "update":
                    task = (
                        await repository.get_task(item.task_id)
                        if item.task_id is not None
                        else None
                    )
                    if task is None:
                        task = self._task_from_payload(payload)
                    uid = payload.get("cal_event_uid")
                    if not uid and task.cal_event_uid:
                        uid_map = self._decode_uid_map(task.cal_event_uid)
                        uid = uid_map.get(item.provider) or uid_map.get("*")
                    local = copy.copy(task)
                    local.cal_event_uid = uid
                    ok = await provider.update_event(local)
                    if not ok:
                        raise RuntimeError("update_event returned False")
                elif op == "delete":
                    uid = str(payload.get("cal_event_uid") or "")
                    if not uid:
                        raise ValueError("missing cal_event_uid for delete operation")
                    ok = await provider.delete_event(uid)
                    if not ok:
                        raise RuntimeError("delete_event returned False")
                else:
                    raise ValueError(f"unsupported outbox operation: {item.operation}")

                await repository.mark_calendar_outbox_succeeded(item.id)
                stats["succeeded"] += 1
            except Exception as exc:
                updated = await repository.mark_calendar_outbox_failed(
                    item.id, f"{type(exc).__name__}: {exc}"
                )
                if updated is not None and updated.status == "dead_letter":
                    stats["dead_letter"] += 1
                else:
                    stats["failed"] += 1

        return stats

    async def test_connection(self, provider: str, config_override: dict | None = None) -> tuple[bool, str]:
        config = self.config_manager.get_all()
        if config_override:
            config.update(config_override)
        normalized = provider.lower().strip()
        if normalized in ("caldav", "icloud"):
            instance = CalDAVProvider(config)
        elif normalized in ("google", "google_calendar"):
            instance = GoogleCalendarProvider(config)
        else:
            return False, "不支持的日历平台，请选择 caldav 或 google"
        try:
            return await instance.test_connection()
        except Exception as exc:
            # Avoid returning exception bodies that may contain credentials/URLs.
            logger.warning("Calendar connection test failed: provider=%s error=%s", normalized, type(exc).__name__)
            return False, f"日历连接失败（{type(exc).__name__}），请检查凭证、网络及日历权限"


calendar_manager = CalendarManager()
