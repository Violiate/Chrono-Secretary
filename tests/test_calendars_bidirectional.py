"""Unit and integration tests for Milestone M2: Bidirectional Calendar & Outbox."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.calendars.caldav_provider import CalDAVProvider
from backend.calendars.google_provider import GoogleCalendarProvider
from backend.calendars.manager import CalendarManager
from backend.core.database import (
    CalendarOutbox,
    configure_database,
    create_db_and_tables,
    get_db_file,
    async_session_factory,
)
from backend.core.repository import repo


class _FakeConfigManager:
    def __init__(self, data: dict):
        self._data = dict(data)

    def get(self, key: str, default=None):
        return self._data.get(key, default)

    def get_all(self) -> dict:
        return dict(self._data)


class TestCalDAVProvider(unittest.IsolatedAsyncioTestCase):
    async def test_list_events_and_get_freebusy(self):
        ics_confirmed_utc = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            b"BEGIN:VEVENT\r\n"
            b"UID:caldav-utc-1\r\n"
            b"SUMMARY:Team Sync\r\n"
            b"DESCRIPTION:Weekly sync\r\n"
            b"DTSTART:20261205T020000Z\r\n"
            b"DTEND:20261205T030000Z\r\n"
            b"STATUS:CONFIRMED\r\n"
            b"RRULE:FREQ=WEEKLY;COUNT=2\r\n"
            b"END:VEVENT\r\n"
            b"END:VCALENDAR\r\n"
        )
        ics_cancelled = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            b"BEGIN:VEVENT\r\n"
            b"UID:caldav-cancel-1\r\n"
            b"SUMMARY:Cancelled Call\r\n"
            b"DTSTART;TZID=Asia/Shanghai:20261205T140000\r\n"
            b"DTEND;TZID=Asia/Shanghai:20261205T150000\r\n"
            b"STATUS:CANCELLED\r\n"
            b"END:VEVENT\r\n"
            b"END:VCALENDAR\r\n"
        )
        ics_all_day_transparent = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            b"BEGIN:VEVENT\r\n"
            b"UID:caldav-allday-1\r\n"
            b"SUMMARY:Holiday Notice\r\n"
            b"DTSTART;VALUE=DATE:20261206\r\n"
            b"DTEND;VALUE=DATE:20261207\r\n"
            b"TRANSP:TRANSPARENT\r\n"
            b"END:VEVENT\r\n"
            b"END:VCALENDAR\r\n"
        )
        ics_all_day_opaque = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
            b"BEGIN:VEVENT\r\n"
            b"UID:caldav-allday-busy\r\n"
            b"SUMMARY:Offsite Day\r\n"
            b"DTSTART;VALUE=DATE:20261207\r\n"
            b"END:VEVENT\r\n"
            b"END:VCALENDAR\r\n"
        )

        mock_cal = MagicMock()
        mock_cal.name = "Work"
        mock_cal.date_search.return_value = [
            SimpleNamespace(data=ics_confirmed_utc),
            SimpleNamespace(data=ics_cancelled),
            SimpleNamespace(data=ics_all_day_transparent),
            SimpleNamespace(data=ics_all_day_opaque),
        ]
        mock_client = MagicMock()
        mock_client.principal.return_value.calendars.return_value = [mock_cal]

        provider = CalDAVProvider(
            {"timezone": "Asia/Shanghai", "caldav_calendar_name": "Work"}
        )
        start = datetime(2026, 12, 5, 0, 0)
        end = datetime(2026, 12, 8, 0, 0)

        with patch.object(provider, "_connect", return_value=mock_client):
            events = await provider.list_events(start, end)
            slots = await provider.get_freebusy(start, end)

        mock_cal.date_search.assert_called()
        call_kwargs = mock_cal.date_search.call_args.kwargs
        self.assertTrue(call_kwargs["expand"])
        self.assertIsNotNone(call_kwargs["start"].tzinfo)
        self.assertIsNotNone(call_kwargs["end"].tzinfo)

        # Cancelled skipped; 3 non-cancelled events parsed.
        self.assertEqual([e.uid for e in events], ["caldav-utc-1", "caldav-allday-1", "caldav-allday-busy"])
        # UTC 02:00 -> Asia/Shanghai 10:00 naive local
        self.assertEqual(events[0].start_time, datetime(2026, 12, 5, 10, 0))
        self.assertEqual(events[0].end_time, datetime(2026, 12, 5, 11, 0))
        self.assertIsNone(events[0].start_time.tzinfo)
        self.assertEqual(events[0].rrule_str, "FREQ=WEEKLY;COUNT=2")
        self.assertEqual(events[0].title, "Team Sync")

        # Transparent event excluded from get_freebusy; opaque all-day event marked is_all_day=True
        self.assertEqual([s.uid for s in slots], ["caldav-utc-1", "caldav-allday-busy"])
        self.assertFalse(slots[0].is_all_day)
        self.assertFalse(slots[0].movable)
        self.assertTrue(slots[1].is_all_day)
        self.assertEqual(slots[1].end_time, datetime(2026, 12, 8, 0, 0))


class TestGoogleCalendarProvider(unittest.IsolatedAsyncioTestCase):
    async def test_list_events_pagination_allday_and_cancelled(self):
        page1 = {
            "items": [
                {
                    "id": "g-ev-1",
                    "summary": "Morning Standup",
                    "description": "Daily",
                    "status": "confirmed",
                    "start": {"dateTime": "2026-12-05T01:30:00Z"},
                    "end": {"dateTime": "2026-12-05T02:00:00Z"},
                    "recurrence": ["RRULE:FREQ=DAILY;COUNT=3"],
                },
                {
                    "id": "g-ev-cancel",
                    "summary": "Dropped",
                    "status": "cancelled",
                    "start": {"dateTime": "2026-12-05T04:00:00+08:00"},
                    "end": {"dateTime": "2026-12-05T05:00:00+08:00"},
                },
            ],
            "nextPageToken": "page-2",
        }
        page2 = {
            "items": [
                {
                    "id": "g-ev-allday",
                    "summary": "Conference",
                    "status": "confirmed",
                    "start": {"date": "2026-12-06"},
                    "end": {"date": "2026-12-07"},
                }
            ]
        }

        mock_service = MagicMock()
        mock_list_call = mock_service.events.return_value.list
        mock_list_call.return_value.execute.side_effect = [page1, page2]

        provider = GoogleCalendarProvider({"timezone": "Asia/Shanghai"})
        start = datetime(2026, 12, 5, 0, 0)
        end = datetime(2026, 12, 8, 0, 0)

        with patch.object(provider, "_service", return_value=mock_service):
            events = await provider.list_events(start, end)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].uid, "g-ev-1")
        self.assertEqual(events[0].start_time, datetime(2026, 12, 5, 9, 30))
        self.assertEqual(events[0].end_time, datetime(2026, 12, 5, 10, 0))
        self.assertIsNone(events[0].start_time.tzinfo)
        self.assertEqual(events[0].rrule_str, "FREQ=DAILY;COUNT=3")

        self.assertEqual(events[1].uid, "g-ev-allday")
        self.assertEqual(events[1].start_time, datetime(2026, 12, 6, 0, 0))
        self.assertEqual(events[1].end_time, datetime(2026, 12, 7, 0, 0))

    async def test_get_freebusy_primary_and_fallback(self):
        mock_service = MagicMock()
        mock_service.freebusy.return_value.query.return_value.execute.return_value = {
            "calendars": {
                "primary": {
                    "busy": [
                        {
                            "start": "2026-12-05T01:00:00Z",
                            "end": "2026-12-05T02:30:00Z",
                        }
                    ]
                }
            }
        }
        provider = GoogleCalendarProvider({"timezone": "Asia/Shanghai"})
        start = datetime(2026, 12, 5, 0, 0)
        end = datetime(2026, 12, 6, 0, 0)

        with patch.object(provider, "_service", return_value=mock_service):
            slots = await provider.get_freebusy(start, end)

        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0].provider, "google")
        self.assertEqual(slots[0].start_time, datetime(2026, 12, 5, 9, 0))
        self.assertEqual(slots[0].end_time, datetime(2026, 12, 5, 10, 30))
        self.assertFalse(slots[0].movable)

        # Fallback to events().list when freebusy().query raises
        mock_service_fb_err = MagicMock()
        mock_service_fb_err.freebusy.return_value.query.return_value.execute.side_effect = RuntimeError("quota")
        mock_service_fb_err.events.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": "g-fallback-1",
                    "summary": "Fallback Event",
                    "status": "confirmed",
                    "start": {"dateTime": "2026-12-05T15:00:00+08:00"},
                    "end": {"dateTime": "2026-12-05T16:00:00+08:00"},
                }
            ]
        }
        with patch.object(provider, "_service", return_value=mock_service_fb_err):
            fb_slots = await provider.get_freebusy(start, end)

        self.assertEqual(len(fb_slots), 1)
        self.assertEqual(fb_slots[0].uid, "g-fallback-1")
        self.assertEqual(fb_slots[0].title, "Fallback Event")
        self.assertEqual(fb_slots[0].start_time, datetime(2026, 12, 5, 15, 0))


class TestCalendarManagerBidirectionalAndOutbox(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._orig_db = get_db_file()
        self._tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._tmp_db = Path(self._tmp_dir.name) / "test_calendars.db"
        configure_database(self._tmp_db)
        await create_db_and_tables()

    async def asyncTearDown(self):
        configure_database(self._orig_db)
        self._tmp_dir.cleanup()

    async def test_merged_list_events_freebusy_dedup_rrule_and_snapshot_hash(self):
        # Local pending schedule (with RRULE and no end_time -> defaults to 30m)
        rec_task = await repo.create_task(
            {
                "task_type": "schedule",
                "title": "Daily Standup",
                "start_time": datetime(2026, 12, 5, 9, 0),
                "end_time": None,
                "rrule_str": "FREQ=DAILY;COUNT=3",
                "status": "pending",
            }
        )
        # Local synced schedule (should deduplicate against remote CalDAV + Google UIDs)
        synced_task = await repo.create_task(
            {
                "task_type": "schedule",
                "title": "Synced Design Review",
                "start_time": datetime(2026, 12, 5, 14, 0),
                "end_time": datetime(2026, 12, 5, 15, 0),
                "cal_event_uid": 'chrono-cal-v1:{"caldav":"cd-sync-1","google":"g-sync-1"}',
                "status": "pending",
            }
        )
        # Local memo_ddl MUST NOT appear as blocking calendar event or busy slot
        await repo.create_task(
            {
                "task_type": "memo_ddl",
                "title": "Submit Tax Form",
                "deadline": datetime(2026, 12, 6, 18, 0),
                "status": "pending",
            }
        )
        # Completed schedule MUST NOT appear
        await repo.create_task(
            {
                "task_type": "schedule",
                "title": "Completed Meeting",
                "start_time": datetime(2026, 12, 5, 11, 0),
                "end_time": datetime(2026, 12, 5, 12, 0),
                "status": "completed",
            }
        )

        caldav_ics_dup = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
            b"UID:cd-sync-1\r\nSUMMARY:Synced Design Review\r\n"
            b"DTSTART;TZID=Asia/Shanghai:20261205T140000\r\n"
            b"DTEND;TZID=Asia/Shanghai:20261205T150000\r\n"
            b"END:VEVENT\r\nEND:VCALENDAR\r\n"
        )
        caldav_ics_ext = (
            b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\n"
            b"UID:cd-ext-1\r\nSUMMARY:Dentist\r\n"
            b"DTSTART;TZID=Asia/Shanghai:20261206T160000\r\n"
            b"DTEND;TZID=Asia/Shanghai:20261206T170000\r\n"
            b"END:VEVENT\r\nEND:VCALENDAR\r\n"
        )
        mock_cal = MagicMock()
        mock_cal.date_search.return_value = [
            SimpleNamespace(data=caldav_ics_dup),
            SimpleNamespace(data=caldav_ics_ext),
        ]
        mock_caldav_client = MagicMock()
        mock_caldav_client.principal.return_value.calendars.return_value = [mock_cal]

        mock_google_service = MagicMock()
        mock_google_service.freebusy.side_effect = RuntimeError("use events list")
        mock_google_service.events.return_value.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": "g-sync-1",
                    "summary": "Synced Design Review",
                    "status": "confirmed",
                    "start": {"dateTime": "2026-12-05T14:00:00+08:00"},
                    "end": {"dateTime": "2026-12-05T15:00:00+08:00"},
                },
                {
                    "id": "g-ext-1",
                    "summary": "Client Call",
                    "status": "confirmed",
                    "start": {"dateTime": "2026-12-07T10:00:00+08:00"},
                    "end": {"dateTime": "2026-12-07T11:00:00+08:00"},
                },
            ]
        }

        cfg = _FakeConfigManager(
            {
                "timezone": "Asia/Shanghai",
                "caldav_enabled": True,
                "google_calendar_enabled": True,
            }
        )
        mgr = CalendarManager(config_manager=cfg)
        start = datetime(2026, 12, 5, 0, 0)
        end = datetime(2026, 12, 8, 0, 0)

        with patch.object(CalDAVProvider, "_connect", return_value=mock_caldav_client), patch.object(
            GoogleCalendarProvider, "_service", return_value=mock_google_service
        ):
            events = await mgr.list_events(start, end, include_local=True)
            events_remote_only = await mgr.list_events(start, end, include_local=False)
            slots = await mgr.get_freebusy(start, end, include_local=True)
            hash1 = await mgr.compute_snapshot_hash(start, end)
            hash2 = await mgr.compute_snapshot_hash(start, end)

            # Mutate remote Google events -> hash must change
            mock_google_service.events.return_value.list.return_value.execute.return_value = {
                "items": [
                    {
                        "id": "g-ext-1",
                        "summary": "Client Call",
                        "status": "confirmed",
                        "start": {"dateTime": "2026-12-07T10:00:00+08:00"},
                        "end": {"dateTime": "2026-12-07T11:00:00+08:00"},
                    },
                    {
                        "id": "g-ext-2",
                        "summary": "Sudden Interview",
                        "status": "confirmed",
                        "start": {"dateTime": "2026-12-07T15:00:00+08:00"},
                        "end": {"dateTime": "2026-12-07T16:00:00+08:00"},
                    },
                ]
            }
            hash3 = await mgr.compute_snapshot_hash(start, end)

        # Expected events (include_local=True):
        # 3 occurrences of Daily Standup + 1 Synced Design Review + 1 cd-ext-1 + 1 g-ext-1 = 6
        self.assertEqual(len(events), 6)
        standups = [e for e in events if e.task_id == rec_task.id]
        self.assertEqual(len(standups), 3)
        self.assertTrue(all(e.end_time - e.start_time == timedelta(minutes=30) for e in standups))
        synced_matches = [e for e in events if "Synced Design Review" in e.title]
        self.assertEqual(len(synced_matches), 1)
        self.assertEqual(synced_matches[0].task_id, synced_task.id)
        self.assertFalse(any("Submit Tax Form" in e.title for e in events))
        self.assertFalse(any("Completed Meeting" in e.title for e in events))

        # include_local=False -> only remote events (4 total: cd-sync-1, cd-ext-1, g-sync-1, g-ext-1)
        self.assertEqual(len(events_remote_only), 4)

        # Freebusy movable flags: local -> True, external -> False
        local_slots = [s for s in slots if s.provider == "local"]
        ext_slots = [s for s in slots if s.provider != "local"]
        self.assertEqual(len(local_slots), 4)
        self.assertTrue(all(s.movable for s in local_slots))
        self.assertEqual(len(ext_slots), 2)
        self.assertTrue(all(not s.movable for s in ext_slots))

        # Snapshot hash stability & change detection
        self.assertEqual(len(hash1), 64)
        self.assertEqual(hash1, hash2)
        self.assertNotEqual(hash1, hash3)

        # Adding a memo_ddl must NOT alter snapshot hash
        await repo.create_task(
            {
                "task_type": "memo_ddl",
                "title": "New DDL",
                "deadline": datetime(2026, 12, 6, 12, 0),
                "status": "pending",
            }
        )
        with patch.object(CalDAVProvider, "_connect", return_value=mock_caldav_client), patch.object(
            GoogleCalendarProvider, "_service", return_value=mock_google_service
        ):
            hash4 = await mgr.compute_snapshot_hash(start, end)
        self.assertEqual(hash3, hash4)

    async def test_outbox_enqueue_retry_success_and_dead_letter(self):
        cfg = _FakeConfigManager(
            {
                "timezone": "Asia/Shanghai",
                "caldav_enabled": True,
                "google_calendar_enabled": False,
            }
        )
        mgr = CalendarManager(config_manager=cfg)

        task = await repo.create_task(
            {
                "task_type": "schedule",
                "title": "Outbox Sync Task",
                "start_time": datetime(2026, 12, 5, 16, 0),
                "end_time": datetime(2026, 12, 5, 17, 0),
                "status": "pending",
            }
        )

        # 1) Create fails -> enqueued in calendar_outbox
        with patch.object(CalDAVProvider, "create_event", side_effect=TimeoutError("caldav timeout")):
            created_uid = await mgr.sync_create_event(task)
        self.assertIsNone(created_uid)

        # Not due yet at `now`, due after 65s
        stats_early = await mgr.flush_outbox(now=datetime.now())
        self.assertEqual(stats_early["processed"], 0)

        # Succeed on retry
        with patch.object(CalDAVProvider, "create_event", return_value="cd-recovered-1") as mock_create:
            stats_ok = await mgr.flush_outbox(now=datetime.now() + timedelta(seconds=120))
        mock_create.assert_called_once()
        self.assertEqual(stats_ok, {"processed": 1, "succeeded": 1, "failed": 0, "dead_letter": 0, "skipped": 0})

        refreshed = await repo.get_task(task.id)
        self.assertIsNotNone(refreshed)
        self.assertEqual(json.loads(refreshed.cal_event_uid.removeprefix("chrono-cal-v1:")), {"caldav": "cd-recovered-1"})

        # 2) Update & Delete failures enqueue and recover
        with patch.object(CalDAVProvider, "update_event", side_effect=OSError("502")):
            upd_ok = await mgr.sync_update_event(refreshed)
        self.assertFalse(upd_ok)

        with patch.object(CalDAVProvider, "delete_event", side_effect=OSError("503")):
            del_ok = await mgr.sync_delete_event(refreshed.cal_event_uid, task_id=refreshed.id)
        self.assertFalse(del_ok)

        with patch.object(CalDAVProvider, "update_event", return_value=True), patch.object(
            CalDAVProvider, "delete_event", return_value=True
        ):
            stats_upd_del = await mgr.flush_outbox(now=datetime.now() + timedelta(seconds=120))
        self.assertEqual(stats_upd_del["processed"], 2)
        self.assertEqual(stats_upd_del["succeeded"], 2)

        # 3) Exponential backoff and dead_letter after max_retries=5
        task2 = await repo.create_task(
            {
                "task_type": "schedule",
                "title": "Dead Letter Task",
                "start_time": datetime(2026, 12, 6, 10, 0),
                "end_time": datetime(2026, 12, 6, 11, 0),
                "status": "pending",
            }
        )
        with patch.object(CalDAVProvider, "create_event", side_effect=RuntimeError("perm fail")):
            await mgr.sync_create_event(task2)

            # Retry 1..4 fail with backoff 60*2^retry_count; retry 5 becomes dead_letter
            future = datetime.now() + timedelta(days=1)
            for expected_retry in range(1, 5):
                res = await mgr.flush_outbox(now=future)
                self.assertEqual(res["failed"], 1)
                self.assertEqual(res["dead_letter"], 0)
                async with async_session_factory() as session:
                    row = (
                        await session.exec(
                            __import__("sqlmodel").select(CalendarOutbox).where(CalendarOutbox.task_id == task2.id)
                        )
                    ).first()
                    self.assertEqual(row.status, "pending")
                    self.assertEqual(row.retry_count, expected_retry)
                    # Verify exponential backoff >= 60 * 2**retry_count seconds from updated_at
                    delta_sec = (row.next_retry_at - row.updated_at).total_seconds()
                    self.assertGreaterEqual(delta_sec, 60 * (2 ** expected_retry) - 1)

            res_final = await mgr.flush_outbox(now=future)
            self.assertEqual(res_final["dead_letter"], 1)

        async with async_session_factory() as session:
            row = (
                await session.exec(
                    __import__("sqlmodel").select(CalendarOutbox).where(CalendarOutbox.task_id == task2.id)
                )
            ).first()
            self.assertEqual(row.status, "dead_letter")
            self.assertEqual(row.retry_count, 5)


if __name__ == "__main__":
    unittest.main()
