"""Offline regression corpus: python -m unittest test_nlu -v.

Fixed clock, no real database writes, network calls or stored credentials.
"""
import unittest
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from backend.core.nlu_engine import NLUEngine
from backend.core.orchestrator import Orchestrator
from backend.core.schemas import ChannelType, IntentType, UnifiedIncomingMessage
from backend.core.temporal import parse_datetime

TZ = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 10, 30, 12, tzinfo=TZ)
REFERENCE = datetime(2026, 11, 5, 9, 15, tzinfo=TZ)


class TemporalTests(unittest.TestCase):
    def test_calendar_validity(self):
        for text in ("2月30日18点", "13月1日18点", "10月30日25点", "10月30日18:99", "2025年2月29日18点", "上午18点"):
            with self.subTest(text=text):
                self.assertIsNone(parse_datetime(text, NOW))
        self.assertEqual(parse_datetime("2028年2月29日18点", NOW).day, 29)

    def test_clock_and_context_policies(self):
        for text, expected in (
            ("18点", datetime(2026, 11, 5, 18, tzinfo=TZ)),
            ("明天", datetime(2026, 10, 31, 9, 15, tzinfo=TZ)),
            ("下周一下午三点半", datetime(2026, 11, 2, 15, 30, tzinfo=TZ)),
            ("大后天18:30:45", datetime(2026, 11, 2, 18, 30, 45, tzinfo=TZ)),
            ("半个小时后", datetime(2026, 10, 30, 12, 30, tzinfo=TZ)),
            ("2天后的17:00", datetime(2026, 11, 1, 17, tzinfo=TZ)),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_datetime(text, NOW, reference=REFERENCE), expected)
        self.assertEqual(parse_datetime("明天3点", NOW).hour, 3)
        self.assertEqual(parse_datetime("1月2日18点", datetime(2026, 12, 30, tzinfo=TZ)).year, 2027)


class ModelBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_offsets_use_now_and_naive_times_are_local(self):
        config = {"llm_api_key": "test-placeholder", "llm_model": "test", "llm_timeout_seconds": 1}
        for payload, expected in (
            ({"intent": "modify_task", "offset_minutes": 30}, NOW.replace(minute=30)),
            ({"intent": "modify_task", "start_time": "2026-10-31T18:00:00"}, datetime(2026, 10, 31, 18, tzinfo=TZ)),
        ):
            response = json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]})
            with patch("backend.core.nlu_engine.config_manager.get", side_effect=lambda key, default=None: config.get(key, default)), \
                 patch("backend.core.nlu_engine._sync_post_chat_completions", return_value=(200, response)):
                result = await NLUEngine()._parse_llm("复杂改期表达", True, now=NOW, reference_time=REFERENCE)
                self.assertEqual(result.start_time, expected)
                self.assertIsNone(result.snooze_minutes)


class NLUCorpusTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = NLUEngine()
        self.clock = patch.object(self.engine, "_now", return_value=NOW)
        self.clock.start()
        self.fallback = patch.object(self.engine, "_parse_llm", new_callable=AsyncMock)
        self.llm = self.fallback.start()
        self.llm.side_effect = AssertionError("Unexpected model fallback")
        self.addCleanup(self.clock.stop)
        self.addCleanup(self.fallback.stop)

    async def test_equivalent_formats_across_entry_points(self):
        expected = datetime(2026, 10, 30, 18, tzinfo=TZ)
        dates = ("10.30日", "10.30", "10月30日", "10月30号", "10/30", "10-30", "2026年10月30日", "2026-10-30", "１０．３０日")
        clocks = ("18点", "18:00", "十八点", "下午6点", "１８：００")
        for date in dates:
            for clock in clocks:
                expr = date + (" " if date[-1].isdigit() else "") + clock
                for text, reply, intent in (
                    ("改成" + expr, True, IntentType.MODIFY_TASK),
                    (expr + "提醒我开会", False, IntentType.CREATE_SCHEDULE),
                    ("开会 " + expr, False, IntentType.CREATE_SCHEDULE),
                    ("#12 改成" + expr, False, IntentType.MODIFY_TASK),
                ):
                    with self.subTest(text=text):
                        result = await self.engine.parse(text, reply, REFERENCE if reply else None)
                        self.assertEqual(result.intent, intent)
                        self.assertEqual(result.start_time, expected)

    async def test_titles_deadlines_and_ranges(self):
        cases = (
            ("30分钟后提醒我拿快递", "拿快递", IntentType.CREATE_SCHEDULE),
            ("提醒我2小时后喝水，并且重复提醒", "喝水", IntentType.CREATE_SCHEDULE),
            ("半个小时后交作业截止", "交作业", IntentType.CREATE_MEMO_DDL),
            ("交报销单最晚要在2天后的17:00截止，提前半天提醒我", "交报销单", IntentType.CREATE_MEMO_DDL),
            ("软件工程作业最晚11月5日23:59截止", "软件工程作业", IntentType.CREATE_MEMO_DDL),
            ("明天14:00至15:30开组会", "开组会", IntentType.CREATE_SCHEDULE),
            ("课堂练习第五章\n题量: 1 满分: 100 作答时间:10-27 11:52至11-07 11:52", "课堂练习第五章", IntentType.CREATE_MEMO_DDL),
        )
        for text, title, intent in cases:
            with self.subTest(text=text):
                result = await self.engine.parse(text)
                self.assertEqual(result.title, title)
                self.assertEqual(result.intent, intent)

    async def test_invalid_and_ambiguous_do_not_write_or_call_model(self):
        for text in ("改成2月30日18点", "改成10.30日25点", "改到明天18点或者后天19点"):
            with self.subTest(text=text):
                result = await self.engine.parse(text, True, REFERENCE)
                self.assertEqual(result.intent, IntentType.UNKNOWN)
                self.assertTrue(result.clarification)

    async def test_reply_actions(self):
        for text, intent in (("已完成", IntentType.COMPLETE_TASK), ("取消", IntentType.CANCEL_TASK), ("推迟半小时", IntentType.MODIFY_TASK), ("提前半天提醒我", IntentType.MODIFY_TASK)):
            with self.subTest(text=text):
                result = await self.engine.parse(text, True, REFERENCE)
                self.assertEqual(result.intent, intent)

    async def test_orchestrator_preserves_duration_and_context(self):
        task = SimpleNamespace(id=12, title="开会", task_type="schedule", status="pending",
                               start_time=REFERENCE, end_time=REFERENCE.replace(hour=10, minute=15),
                               deadline=None, cal_event_uid=None, remind_advance_minutes=[10], rrule_str=None)
        async def update(task_id, updates):
            for key, value in updates.items():
                setattr(task, key, value)
            return task
        msg = UnifiedIncomingMessage(channel=ChannelType.TELEGRAM, sender_id="test", message_id="test",
                                     reply_to_msg_id="quoted", text="改成10.30日18点")
        with patch("backend.core.orchestrator.nlu_engine", self.engine), \
             patch("backend.core.orchestrator.repo.get_task_by_msg_id", AsyncMock(return_value=task)), \
             patch("backend.core.orchestrator.repo.update_task", AsyncMock(side_effect=update)) as save, \
             patch("backend.core.scheduler.scheduler_manager.reschedule_task_jobs", AsyncMock()):
            response, _ = await Orchestrator()._process(msg)
            self.assertIn("已更新", response)
            self.assertEqual(task.start_time, datetime(2026, 10, 30, 18))
            self.assertEqual(task.end_time, datetime(2026, 10, 30, 19))
            msg.text = "改成2月30日18点"
            response, _ = await Orchestrator()._process(msg)
            self.assertIn("无效", response)
            self.assertEqual(save.await_count, 1)


if __name__ == "__main__":
    unittest.main()
