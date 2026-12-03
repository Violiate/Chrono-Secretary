"""Google Calendar OAuth event CRUD without blocking the asyncio loop."""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta
from typing import Any, TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5
from zoneinfo import ZoneInfo

from backend.core.schemas import (
    BaseCalendarProvider,
    CalendarBusySlot,
    CalendarEventRecord,
)

if TYPE_CHECKING:
    from backend.core.database import TaskItem


class GoogleCalendarProvider(BaseCalendarProvider):
    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.calendar_id = self.config.get("google_calendar_id") or "primary"

    def _service(self):
        import httplib2
        from google.oauth2.credentials import Credentials
        from google_auth_httplib2 import AuthorizedHttp
        from googleapiclient.discovery import build

        info = self.config.get("google_credentials") or {}
        if isinstance(info, str):
            info = json.loads(info)
        if not isinstance(info, dict):
            raise ValueError("Google OAuth 凭证必须是 JSON 对象")
        credentials = Credentials(
            token=info.get("token") or info.get("access_token"),
            refresh_token=info.get("refresh_token") or self.config.get("google_refresh_token"),
            token_uri=info.get("token_uri") or "https://oauth2.googleapis.com/token",
            client_id=info.get("client_id") or self.config.get("google_client_id"),
            client_secret=info.get("client_secret") or self.config.get("google_client_secret"),
            scopes=["https://www.googleapis.com/auth/calendar.events", "https://www.googleapis.com/auth/calendar.readonly"],
        )
        if not credentials.token and not credentials.refresh_token:
            raise ValueError("请配置 Google OAuth Refresh Token 或有效 Access Token")
        timeout = float(self.config.get("calendar_timeout_seconds", 30))
        # AuthorizedHttp refreshes expired tokens using the same bounded transport.
        http = AuthorizedHttp(credentials, http=httplib2.Http(timeout=timeout))
        return build("calendar", "v3", http=http, cache_discovery=False)

    def _tz(self) -> ZoneInfo:
        return ZoneInfo(self.config.get("timezone", "Asia/Shanghai"))

    def _aware(self, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=self._tz())

    def _parse_iso_to_naive(self, value: str) -> datetime:
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is not None:
            return parsed.astimezone(self._tz()).replace(tzinfo=None, microsecond=0)
        return parsed.replace(microsecond=0)

    def _parse_google_dt(self, dt_obj: dict[str, Any] | None) -> tuple[datetime | None, bool]:
        if not isinstance(dt_obj, dict):
            return None, False
        dt_str = dt_obj.get("dateTime")
        if dt_str:
            return self._parse_iso_to_naive(str(dt_str)), False
        d_str = dt_obj.get("date")
        if d_str:
            parsed_date = date.fromisoformat(str(d_str).strip())
            return datetime(parsed_date.year, parsed_date.month, parsed_date.day, 0, 0, 0), True
        return None, False

    def _body(self, task: TaskItem) -> dict[str, Any]:
        is_ddl = task.task_type == "memo_ddl"
        start = task.deadline if is_ddl else task.start_time
        if start is None:
            raise ValueError("同步日历需要日程开始时间或备忘录截止时间")
        start = self._aware(start)
        end = self._aware(task.end_time) if not is_ddl and task.end_time else start + timedelta(minutes=30)
        if end <= start:
            raise ValueError("日历事件结束时间必须晚于开始时间")
        timezone_name = self.config.get("timezone", "Asia/Shanghai")
        advances = task.remind_advance_minutes or self.config.get(
            "default_ddl_advances" if is_ddl else "default_schedule_remind_minutes",
            [1440, 720] if is_ddl else [10, 0],
        )
        # Google accepts at most five overrides, between zero and four weeks.
        minutes = sorted(set(int(value) for value in advances))
        if any(value < 0 or value > 40320 for value in minutes):
            raise ValueError("Google 日历提前提醒需在 0 至 40320 分钟内")
        if len(minutes) > 5:
            raise ValueError("Google 日历最多允许五个提醒")
        body: dict[str, Any] = {
            "summary": ("[DDL截止] " if is_ddl else "") + task.title,
            "description": task.description or "",
            "start": {"dateTime": start.isoformat(), "timeZone": timezone_name},
            "end": {"dateTime": end.isoformat(), "timeZone": timezone_name},
            "status": "cancelled" if task.status == "cancelled" else "confirmed",
            "reminders": {"useDefault": False, "overrides": [{"method": "popup", "minutes": value} for value in minutes]},
            "recurrence": [],
        }
        if task.rrule_str:
            rule = task.rrule_str.strip()
            body["recurrence"] = [rule if rule.upper().startswith("RRULE:") else f"RRULE:{rule}"]
        return body

    @staticmethod
    def _close(service) -> None:
        close = getattr(service, "close", None)
        if close is not None:
            close()

    def _create(self, task: TaskItem) -> str:
        from googleapiclient.errors import HttpError

        body = self._body(task)
        identity = f"chrono:{task.id}:{task.created_at}:{task.source_channel}:{task.sender_id}"
        # Google IDs use base32hex characters; a UUID hex is a valid subset.
        event_id = uuid5(NAMESPACE_URL, identity).hex
        body["id"] = event_id
        service = self._service()
        try:
            try:
                event = service.events().insert(calendarId=self.calendar_id, body=body).execute()
            except HttpError as exc:
                if exc.resp.status != 409:
                    raise
                event = service.events().get(calendarId=self.calendar_id, eventId=event_id).execute()
            return str(event["id"])
        finally:
            self._close(service)

    async def create_event(self, task: TaskItem) -> str:
        return await asyncio.to_thread(self._create, task)

    def _update(self, task: TaskItem) -> bool:
        if not task.cal_event_uid:
            return False
        body = self._body(task)
        service = self._service()
        try:
            service.events().patch(calendarId=self.calendar_id, eventId=task.cal_event_uid, body=body).execute()
            return True
        finally:
            self._close(service)

    async def update_event(self, task: TaskItem) -> bool:
        return await asyncio.to_thread(self._update, task)

    def _delete(self, cal_event_uid: str) -> bool:
        from googleapiclient.errors import HttpError

        service = self._service()
        try:
            try:
                service.events().delete(calendarId=self.calendar_id, eventId=cal_event_uid).execute()
            except HttpError as exc:
                if exc.resp.status not in (404, 410):
                    raise
            return True
        finally:
            self._close(service)

    async def delete_event(self, cal_event_uid: str) -> bool:
        return await asyncio.to_thread(self._delete, cal_event_uid)

    def _list_events_from_service(
        self,
        service: Any,
        start_aware: datetime,
        end_aware: datetime,
    ) -> list[tuple[CalendarEventRecord, bool, bool]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            kwargs: dict[str, Any] = {
                "calendarId": self.calendar_id,
                "timeMin": start_aware.isoformat(),
                "timeMax": end_aware.isoformat(),
                "singleEvents": True,
                "orderBy": "startTime",
            }
            if page_token:
                kwargs["pageToken"] = page_token
            resp = service.events().list(**kwargs).execute()
            if isinstance(resp, dict):
                batch = resp.get("items") or []
                if isinstance(batch, list):
                    items.extend(batch)
                next_token = resp.get("nextPageToken")
                if isinstance(next_token, str) and next_token:
                    page_token = next_token
                    continue
            break

        results: list[tuple[CalendarEventRecord, bool, bool]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", "confirmed") or "confirmed").strip().lower()
            if status == "cancelled":
                continue
            start_dt, is_all_day = self._parse_google_dt(item.get("start"))
            if start_dt is None:
                continue
            end_dt, _ = self._parse_google_dt(item.get("end"))
            if end_dt is None or end_dt <= start_dt:
                end_dt = start_dt + (timedelta(days=1) if is_all_day else timedelta(minutes=30))

            uid = str(item.get("id") or item.get("iCalUID") or "")
            title = str(item.get("summary") or "")
            description = item.get("description")
            recurrence = item.get("recurrence")
            rrule_str: str | None = None
            if isinstance(recurrence, list) and recurrence:
                for line in recurrence:
                    text_line = str(line).strip()
                    if text_line.upper().startswith("RRULE:"):
                        rrule_str = text_line[6:]
                        break
                    if "FREQ=" in text_line.upper():
                        rrule_str = text_line
                        break
            transparency = str(item.get("transparency") or "opaque").strip().lower()
            is_transparent = transparency == "transparent"

            record = CalendarEventRecord(
                provider="google",
                uid=uid,
                title=title,
                description=str(description) if description is not None else None,
                start_time=start_dt,
                end_time=end_dt,
                status=status or "confirmed",
                rrule_str=rrule_str,
            )
            results.append((record, is_all_day, is_transparent))

        results.sort(key=lambda entry: (entry[0].start_time, entry[0].end_time, entry[0].uid))
        return results

    def _list_events_with_flags(
        self, start: datetime, end: datetime
    ) -> list[tuple[CalendarEventRecord, bool, bool]]:
        start_aware = self._aware(start)
        end_aware = self._aware(end)
        service = self._service()
        try:
            return self._list_events_from_service(service, start_aware, end_aware)
        finally:
            self._close(service)

    async def list_events(self, start: datetime, end: datetime) -> list[CalendarEventRecord]:
        items = await asyncio.to_thread(self._list_events_with_flags, start, end)
        return [record for record, _, _ in items]

    def _get_freebusy_sync(self, start: datetime, end: datetime) -> list[CalendarBusySlot]:
        start_aware = self._aware(start)
        end_aware = self._aware(end)
        tz_name = self.config.get("timezone", "Asia/Shanghai")
        service = self._service()
        try:
            try:
                fb_resp = (
                    service.freebusy()
                    .query(
                        body={
                            "timeMin": start_aware.isoformat(),
                            "timeMax": end_aware.isoformat(),
                            "timeZone": tz_name,
                            "items": [{"id": self.calendar_id}],
                        }
                    )
                    .execute()
                )
            except Exception:
                fb_resp = None

            if isinstance(fb_resp, dict) and isinstance(fb_resp.get("calendars"), dict):
                calendars_map = fb_resp["calendars"]
                cal_info = calendars_map.get(self.calendar_id)
                if cal_info is None and len(calendars_map) == 1:
                    cal_info = next(iter(calendars_map.values()))
                if (
                    isinstance(cal_info, dict)
                    and not cal_info.get("errors")
                    and isinstance(cal_info.get("busy"), list)
                ):
                    slots: list[CalendarBusySlot] = []
                    for idx, period in enumerate(cal_info["busy"]):
                        if not isinstance(period, dict):
                            continue
                        s_raw, e_raw = period.get("start"), period.get("end")
                        if not s_raw or not e_raw:
                            continue
                        s_dt = self._parse_iso_to_naive(str(s_raw))
                        e_dt = self._parse_iso_to_naive(str(e_raw))
                        if e_dt <= s_dt:
                            continue
                        slots.append(
                            CalendarBusySlot(
                                provider="google",
                                uid=f"google-fb:{idx}:{s_dt.isoformat()}",
                                title="",
                                start_time=s_dt,
                                end_time=e_dt,
                                is_all_day=False,
                                movable=False,
                                status="confirmed",
                            )
                        )
                    slots.sort(key=lambda s: (s.start_time, s.end_time, s.uid))
                    return slots

            # Fallback to events().list when freebusy().query is unavailable or errors out.
            items = self._list_events_from_service(service, start_aware, end_aware)
            return [
                CalendarBusySlot(
                    provider="google",
                    uid=record.uid,
                    title=record.title,
                    start_time=record.start_time,
                    end_time=record.end_time,
                    is_all_day=is_all_day,
                    movable=False,
                    status=record.status,
                )
                for record, is_all_day, is_transparent in items
                if not is_transparent and (record.status or "").lower() != "cancelled"
            ]
        finally:
            self._close(service)

    async def get_freebusy(self, start: datetime, end: datetime) -> list[CalendarBusySlot]:
        return await asyncio.to_thread(self._get_freebusy_sync, start, end)

    def _test(self) -> tuple[bool, str]:
        service = self._service()
        try:
            service.events().list(calendarId=self.calendar_id, maxResults=1).execute()
            return True, "Google Calendar 连接成功"
        finally:
            self._close(service)

    async def test_connection(self) -> tuple[bool, str]:
        return await asyncio.to_thread(self._test)
