"""Sprint 2 测试：CP-SAT 神经符号求解器（200 组随机属性测试 + LLM 自修正）与事件溯源记忆。"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from backend.agent.memory import MemoryManager, memory_manager
from backend.agent.solver import NeuroSymbolicSolver, SLOT_MINUTES, neuro_solver
from backend.core.database import (
    configure_database,
    create_db_and_tables,
    get_db_file,
)
from backend.core.repository import repo
from backend.core.schemas import (
    CalendarBusySlot,
    LLMCallMetrics,
    MemoryType,
    SchedulingProblemSpec,
    SolverBlockSpec,
    TaskEventType,
)


def _intervals_overlap(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


def _sleep_windows_for_range(
    win_start: datetime, win_end: datetime, sleep_start_hour: int, sleep_end_hour: int
) -> list[tuple[datetime, datetime]]:
    if sleep_start_hour == sleep_end_hour:
        return []
    windows: list[tuple[datetime, datetime]] = []
    cur = (win_start - timedelta(days=1)).date()
    end_d = (win_end + timedelta(days=1)).date()
    while cur <= end_d:
        base = datetime(cur.year, cur.month, cur.day)
        if sleep_start_hour > sleep_end_hour:
            s = base.replace(hour=sleep_start_hour, minute=0)
            e = (base + timedelta(days=1)).replace(hour=sleep_end_hour, minute=0)
        else:
            s = base.replace(hour=sleep_start_hour, minute=0)
            e = base.replace(hour=sleep_end_hour, minute=0)
        if e > win_start and s < win_end:
            windows.append((s, e))
        cur += timedelta(days=1)
    return windows


class TestNeuroSymbolicSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.solver = NeuroSymbolicSolver(max_solve_seconds=5.0)

    def _assert_zero_conflicts(
        self, spec: SchedulingProblemSpec, placements: list
    ) -> None:
        # 1. 每个放置必须在窗口与自身边界内
        task_map = {t.block_id: t for t in spec.tasks}
        sleep_windows = (
            []
            if spec.allow_sleep_override
            else _sleep_windows_for_range(
                spec.window_start,
                spec.window_end,
                spec.sleep_start_hour,
                spec.sleep_end_hour,
            )
        )

        for p in placements:
            self.assertGreaterEqual(p.start_time, spec.window_start)
            self.assertLessEqual(p.end_time, spec.window_end)
            self.assertLess(p.start_time, p.end_time)
            src = task_map[p.source_task_key]
            if src.deadline is not None:
                self.assertLessEqual(p.end_time, src.deadline)
            if src.earliest_start is not None and not (
                src.existing_task_id is not None and src.movable
            ):
                self.assertGreaterEqual(p.start_time, src.earliest_start)

            # 不与任何固定忙碌时段重叠
            for busy in spec.fixed_busy_slots:
                if (busy.status or "").lower() == "cancelled":
                    continue
                self.assertFalse(
                    _intervals_overlap(p.start_time, p.end_time, busy.start_time, busy.end_time),
                    f"Placement {p.block_id} overlaps busy slot {busy.uid}",
                )

            # 不与睡眠禁区重叠
            for s_start, s_end in sleep_windows:
                self.assertFalse(
                    _intervals_overlap(p.start_time, p.end_time, s_start, s_end),
                    f"Placement {p.block_id} overlaps sleep blackout {s_start}..{s_end}",
                )

        # 2. 任意两个放置两两不重叠
        for i in range(len(placements)):
            for j in range(i + 1, len(placements)):
                pi, pj = placements[i], placements[j]
                self.assertFalse(
                    _intervals_overlap(pi.start_time, pi.end_time, pj.start_time, pj.end_time),
                    f"Placements {pi.block_id} and {pj.block_id} overlap",
                )

        # 3. 拆分块内部有序且总时长匹配，逻辑依赖满足
        by_source: dict[str, list] = {}
        for p in placements:
            by_source.setdefault(p.source_task_key, []).append(p)
        for src_id, parts in by_source.items():
            parts.sort(key=lambda x: x.start_time)
            for idx in range(len(parts) - 1):
                self.assertLessEqual(parts[idx].end_time, parts[idx + 1].start_time)
            expected_slots = (task_map[src_id].duration_minutes + SLOT_MINUTES - 1) // SLOT_MINUTES
            total_mins = sum(p.duration_minutes for p in parts)
            self.assertEqual(total_mins, expected_slots * SLOT_MINUTES)

        for src_id, parts in by_source.items():
            src = task_map[src_id]
            first_start = min(p.start_time for p in parts)
            for dep in src.depends_on:
                dep_parts = by_source.get(dep, [])
                self.assertTrue(dep_parts)
                dep_last_end = max(p.end_time for p in dep_parts)
                self.assertGreaterEqual(first_start, dep_last_end)

    def test_200_randomized_dense_calendar_and_ddl_properties(self) -> None:
        """200 组随机高密度日历 + DDL 属性测试：可行场景 0.0% 冲突，过载场景 100% 精准 UNSAT 归因。"""
        rng = random.Random(20261203)
        base_day = datetime(2026, 12, 7, 8, 0)

        feasible_count = 0
        overloaded_count = 0

        for case_idx in range(200):
            days = rng.choice([1, 2])
            win_start = base_day + timedelta(days=case_idx % 5)
            win_end = win_start + timedelta(hours=14 + (days - 1) * 24)  # 08:00 到 22:00(+24h)

            # 构造高密度随机固定忙碌块（包含非 15 分钟整点的真实外部日历事件）
            busy_slots: list[CalendarBusySlot] = []
            busy_intervals_min: list[tuple[int, int]] = []
            num_busy = rng.randint(2, 5 * days)
            for b_idx in range(num_busy):
                day_off = rng.randint(0, days - 1)
                start_h = rng.randint(8, 20)
                start_m = rng.choice([0, 5, 15, 30, 45])
                dur_m = rng.choice([30, 45, 60, 90])
                b_start = win_start.replace(hour=start_h, minute=start_m) + timedelta(days=day_off)
                b_end = b_start + timedelta(minutes=dur_m)
                if b_end <= win_end:
                    busy_slots.append(
                        CalendarBusySlot(
                            provider="google",
                            uid=f"busy_{case_idx}_{b_idx}",
                            title=f"Fixed Meeting {b_idx}",
                            start_time=b_start,
                            end_time=b_end,
                            movable=False,
                        )
                    )
                    busy_intervals_min.append(
                        (
                            int((b_start - win_start).total_seconds() // 60),
                            int((b_end - win_start).total_seconds() // 60),
                        )
                    )

            # 前 130 组偏可行高密度（含拆分/依赖/可移动任务），后 70 组强制构造时间破产过载
            force_overload = case_idx >= 130
            tasks: list[SolverBlockSpec] = []

            if not force_overload:
                # 仅生成可放入可用空档的小/中任务，或用真实调度验证
                num_tasks = rng.randint(2, 6)
                for t_idx in range(num_tasks):
                    dur = rng.choice([30, 45, 60, 90, 120, 150])
                    splittable = rng.choice([True, False])
                    chunk = rng.choice([60, 90, 120])
                    prio = rng.randint(1, 10)
                    focus = rng.randint(1, 3)
                    deps = [f"t_{t_idx - 1}"] if (t_idx > 0 and rng.random() < 0.25) else []
                    dl_hour_offset = rng.randint(10, 14 + (days - 1) * 24)
                    dl = min(win_end, win_start + timedelta(hours=dl_hour_offset))
                    if (dl - win_start).total_seconds() / 60 < dur:
                        dl = win_end
                    tasks.append(
                        SolverBlockSpec(
                            block_id=f"t_{t_idx}",
                            title=f"Task {case_idx}-{t_idx}",
                            duration_minutes=dur,
                            deadline=dl,
                            priority=prio,
                            focus_level=focus,
                            depends_on=deps,
                            splittable=splittable,
                            chunk_minutes=chunk,
                        )
                    )
            else:
                # 确定性过载：计算可用 15m 槽位后注入超出容量 >= 60 分钟的严格同窗口任务
                spec_probe = SchedulingProblemSpec(
                    window_start=win_start,
                    window_end=win_end,
                    sleep_start_hour=23,
                    sleep_end_hour=7,
                    allow_sleep_override=False,
                    fixed_busy_slots=busy_slots,
                    tasks=[],
                )
                origin = win_start
                h_slots = int((win_end - origin).total_seconds() // (SLOT_MINUTES * 60))
                blocked = self.solver._build_blocked_intervals(spec_probe, origin, h_slots)
                free_slots = sum(
                    1
                    for s in range(h_slots)
                    if not any(bs <= s < be for bs, be in blocked)
                )
                free_mins = free_slots * SLOT_MINUTES
                target_total_mins = free_mins + rng.choice([60, 90, 120, 180])
                remaining = target_total_mins
                t_idx = 0
                while remaining > 0:
                    take = min(remaining, rng.choice([60, 90, 120]))
                    tasks.append(
                        SolverBlockSpec(
                            block_id=f"ov_{t_idx}",
                            title=f"Overload Task {t_idx}",
                            duration_minutes=take,
                            deadline=win_end,
                            priority=rng.randint(1, 10),
                            focus_level=rng.randint(1, 3),
                            splittable=True,
                            chunk_minutes=120,
                        )
                    )
                    remaining -= take
                    t_idx += 1

            spec = SchedulingProblemSpec(
                window_start=win_start,
                window_end=win_end,
                sleep_start_hour=23,
                sleep_end_hour=7,
                allow_sleep_override=False,
                tasks=tasks,
                fixed_busy_slots=busy_slots,
                slot_energy_weights={9: 95, 10: 90, 14: 80, 19: 50},
            )
            res = self.solver.solve(spec)
            self.assertIn(res.status, ("OPTIMAL", "FEASIBLE", "INFEASIBLE"))

            if res.status in ("OPTIMAL", "FEASIBLE"):
                feasible_count += 1
                self.assertFalse(force_overload)
                self._assert_zero_conflicts(spec, res.placements)
            else:
                overloaded_count += 1
                self.assertIsNotNone(res.conflict)
                conflict = res.conflict
                assert conflict is not None
                self.assertGreater(conflict.deficit_minutes, 0)
                self.assertGreaterEqual(len(conflict.minimal_conflict_set), 1)
                self.assertGreaterEqual(len(conflict.tradeoff_options), 2)
                self.assertLessEqual(len(conflict.tradeoff_options), 3)
                for opt in conflict.tradeoff_options:
                    self.assertIn("id", opt)
                    self.assertIn("label", opt)
                    self.assertIn("summary", opt)
                    self.assertIn("drop_or_defer_ids", opt)
                    self.assertIn("recovered_minutes", opt)

                if force_overload:
                    self.assertEqual(
                        conflict.deficit_minutes,
                        max(0, conflict.total_required_minutes - conflict.total_available_minutes),
                    )
                    # 验证移除 minimal_conflict_set 后剩余集合一定可行（真正最小冲突归因）
                    drop_set = set(conflict.minimal_conflict_set)
                    reduced_tasks = [t for t in spec.tasks if t.block_id not in drop_set]
                    reduced_spec = spec.model_copy(update={"tasks": reduced_tasks})
                    reduced_res = self.solver.solve(reduced_spec)
                    self.assertIn(reduced_res.status, ("OPTIMAL", "FEASIBLE"))
                    self._assert_zero_conflicts(reduced_spec, reduced_res.placements)

        self.assertGreater(feasible_count, 50)
        self.assertGreaterEqual(overloaded_count, 70)

    def test_soft_objectives_energy_buffer_and_perturbation(self) -> None:
        win_start = datetime(2026, 12, 8, 9, 0)
        win_end = datetime(2026, 12, 8, 18, 0)
        spec = SchedulingProblemSpec(
            window_start=win_start,
            window_end=win_end,
            slot_energy_weights={9: 100, 10: 95, 11: 40, 14: 30, 15: 25, 16: 20},
            tasks=[
                SolverBlockSpec(
                    block_id="existing_move",
                    title="旧日程",
                    duration_minutes=60,
                    earliest_start=datetime(2026, 12, 8, 15, 0),
                    existing_task_id=42,
                    movable=True,
                    focus_level=1,
                    priority=5,
                ),
                SolverBlockSpec(
                    block_id="hf_1",
                    title="深度写作",
                    duration_minutes=60,
                    focus_level=3,
                    priority=9,
                ),
                SolverBlockSpec(
                    block_id="hf_2",
                    title="算法推导",
                    duration_minutes=60,
                    focus_level=3,
                    priority=8,
                ),
            ],
        )
        res = self.solver.solve(spec)
        self.assertEqual(res.status, "OPTIMAL")
        by_id = {p.block_id: p for p in res.placements}
        # 已有可移动任务无冲突时保持原位
        self.assertFalse(by_id["existing_move"].moved_from_original)
        self.assertEqual(by_id["existing_move"].start_time, datetime(2026, 12, 8, 15, 0))
        # 两个高专注任务之间留出 >= 30 分钟缓冲
        p1, p2 = sorted([by_id["hf_1"], by_id["hf_2"]], key=lambda p: p.start_time)
        gap_mins = (p2.start_time - p1.end_time).total_seconds() / 60.0
        self.assertGreaterEqual(gap_mins, 30.0)


class TestSolverSelfCorrectionLoop(unittest.IsolatedAsyncioTestCase):
    async def test_formalize_and_solve_self_correction_retries_up_to_2(self) -> None:
        now = datetime(2026, 12, 9, 9, 0)
        invalid_window = SchedulingProblemSpec(
            window_start=datetime(2026, 12, 9, 18, 0),
            window_end=datetime(2026, 12, 9, 9, 0),  # 违反 window_end > window_start
            tasks=[SolverBlockSpec(block_id="a", title="A", duration_minutes=60)],
        )
        invalid_cycle = SchedulingProblemSpec(
            window_start=datetime(2026, 12, 9, 9, 0),
            window_end=datetime(2026, 12, 9, 18, 0),
            tasks=[
                SolverBlockSpec(block_id="a", title="A", duration_minutes=60, depends_on=["b"]),
                SolverBlockSpec(block_id="b", title="B", duration_minutes=60, depends_on=["a"]),
            ],
        )
        valid_spec = SchedulingProblemSpec(
            window_start=datetime(2026, 12, 9, 9, 0),
            window_end=datetime(2026, 12, 9, 18, 0),
            tasks=[
                SolverBlockSpec(block_id="a", title="调研", duration_minutes=60, priority=8),
                SolverBlockSpec(
                    block_id="b",
                    title="写方案",
                    duration_minutes=90,
                    depends_on=["a"],
                    priority=9,
                ),
            ],
        )
        dummy_metrics = LLMCallMetrics(model="mock-llm", total_tokens=120)
        mock_structured = AsyncMock(
            side_effect=[
                (invalid_window, dummy_metrics),
                (invalid_cycle, dummy_metrics),
                (valid_spec, dummy_metrics),
            ]
        )

        with patch("backend.agent.solver.llm_client.structured_output", mock_structured):
            spec, res, log = await neuro_solver.formalize_and_solve(
                "先做1小时调研再写1.5小时方案",
                now=now,
                max_retries=2,
            )

        self.assertEqual(mock_structured.await_count, 3)
        self.assertEqual(len(log), 3)
        self.assertFalse(log[0]["valid"])
        self.assertFalse(log[1]["valid"])
        self.assertTrue(log[2]["valid"])
        self.assertEqual(res.status, "OPTIMAL")
        self.assertEqual(len(spec.tasks), 2)
        # 验证错误反馈已传给后续重试消息
        third_call_messages = mock_structured.await_args_list[2].args[0]
        joined = "\n".join(m["content"] for m in third_call_messages)
        self.assertIn("循环依赖", joined)


class TestMemoryAndReflection(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._orig_db = get_db_file()
        self._tmpdir = tempfile.TemporaryDirectory()
        self._tmp_db = Path(self._tmpdir.name) / "test_memory.db"
        configure_database(self._tmp_db)
        await create_db_and_tables()
        self.mm = MemoryManager()

    async def asyncTearDown(self) -> None:
        configure_database(self._orig_db)
        self._tmpdir.cleanup()

    async def test_reflection_consolidator_inflation_heatmap_and_procrastination(self) -> None:
        sid = "user_reflect"
        base_t = datetime(2026, 12, 1, 9, 0)
        # 1. 实验报告耗时膨胀系数: 60 -> 99 (1.65x), 100 -> 165 (1.65x)
        await self.mm.record_event(
            1,
            TaskEventType.COMPLETED,
            category="experiment_report",
            sender_id=sid,
            planned_minutes=60,
            actual_minutes=99,
            scheduled_hour=10,
            created_at=base_t,
        )
        await self.mm.record_event(
            2,
            TaskEventType.COMPLETED,
            category="experiment_report",
            sender_id=sid,
            planned_minutes=100,
            actual_minutes=165,
            scheduled_hour=10,
            created_at=base_t + timedelta(hours=2),
        )
        # 2. 时段热力图: 7点 1按时 + 9推迟 => 10.0; 10点 2按时 => 100.0
        await self.mm.record_event(
            3,
            TaskEventType.COMPLETED,
            category="study",
            sender_id=sid,
            scheduled_hour=7,
            created_at=base_t + timedelta(days=1),
        )
        for i in range(9):
            await self.mm.record_event(
                10 + i,
                TaskEventType.DEFERRED,
                category="study",
                sender_id=sid,
                defer_minutes=60,
                scheduled_hour=7,
                created_at=base_t + timedelta(days=1, minutes=i + 1),
            )

        # 3. 连续 3 次推迟的在办任务
        task = await repo.create_task(
            {
                "title": "写毕业论文开题报告",
                "task_type": "memo_ddl",
                "deadline": base_t + timedelta(days=5),
                "sender_id": sid,
            }
        )
        for k in range(3):
            await self.mm.record_event(
                task.id,
                TaskEventType.DEFERRED,
                category="thesis",
                sender_id=sid,
                defer_minutes=120,
                scheduled_hour=14,
                created_at=base_t + timedelta(days=2, hours=k),
            )

        with patch("backend.agent.memory.llm_client.embed_texts", AsyncMock(return_value=[])):
            summary = await self.mm.run_reflection(sid, now=base_t + timedelta(days=3))

        self.assertAlmostEqual(summary["bias_ratios"]["experiment_report"], 1.65, places=2)
        self.assertAlmostEqual(summary["slot_heatmap"][7], 10.0, places=1)
        self.assertAlmostEqual(summary["slot_heatmap"][10], 100.0, places=1)
        self.assertEqual(len(summary["procrastination_alerts"]), 1)
        alert = summary["procrastination_alerts"][0]
        self.assertEqual(alert["task_id"], task.id)
        self.assertEqual(alert["micro_step_minutes"], 15)
        self.assertGreaterEqual(alert["consecutive_deferrals"], 3)

    async def test_hybrid_rrf_fts5_fallback_pin_decay_and_punctuation_safety(self) -> None:
        sid = "user_recall"
        t_old = datetime(2026, 9, 1, 10, 0)
        t_now = datetime(2026, 12, 1, 10, 0)

        # 向量模式：Mock embed_texts，m1 与 query 完全同向，m2 垂直
        async def _fake_embed(texts: list[str]) -> list[list[float]]:
            out: list[list[float]] = []
            for txt in texts:
                if "深度工作" in txt or "论文" in txt:
                    out.append([1.0, 0.0, 0.0])
                elif "买菜" in txt:
                    out.append([0.0, 1.0, 0.0])
                else:
                    out.append([0.2, 0.2, 0.9])
            return out

        with patch("backend.agent.memory.llm_client.embed_texts", side_effect=_fake_embed):
            m1 = await self.mm.add_memory(
                sid,
                MemoryType.SEMANTIC,
                "上午10点适合深度工作写论文",
                category="focus",
                key="focus_10am",
                confidence=0.8,
                pinned=True,
                now=t_old,
            )
            m2 = await self.mm.add_memory(
                sid,
                MemoryType.EPISODIC,
                "下午去超市买菜并准备晚饭",
                category="errand",
                key="errand_shop",
                confidence=0.9,
                pinned=False,
                now=t_old,
            )
            recalled = await self.mm.recall(sid, "论文深度工作", top_k=5, now=t_now)

        self.assertGreaterEqual(len(recalled), 1)
        self.assertEqual(recalled[0]["id"], m1.id)
        self.assertIsNotNone(recalled[0].get("fts_rank"))
        self.assertIsNotNone(recalled[0].get("vector_rank"))
        self.assertTrue(recalled[0]["pinned"])

        # FTS5-only 降级模式（Embedding API 关闭）
        with patch("backend.agent.memory.llm_client.embed_texts", AsyncMock(return_value=[])):
            fallback_hits = await self.mm.recall(sid, "买菜", top_k=5, now=t_now)
            self.assertEqual(len(fallback_hits), 1)
            self.assertEqual(fallback_hits[0]["id"], m2.id)
            self.assertIsNone(fallback_hits[0].get("vector_rank"))

            # 恶意/特殊标点与 FTS5 操作符查询不得抛 OperationalError
            weird_queries = [
                "--- ::: *** ### ^ \"\"\" OR AND NOT NEAR",
                "***",
                "论文:工作-测试#1*AND(OR)",
                "",
            ]
            for q in weird_queries:
                res = await self.mm.recall(sid, q, top_k=5, now=t_now)
                self.assertIsInstance(res, list)

    async def test_conflict_arbitration_and_memory_crud(self) -> None:
        sid = "user_crud"
        with patch("backend.agent.memory.llm_client.embed_texts", AsyncMock(return_value=[])):
            mem = await self.mm.add_memory(
                sid,
                MemoryType.SEMANTIC,
                "用户分时段履约热力图：07:00 按时完成率仅 10%。",
                category="schedule_habit",
                key="slot_heatmap",
                structured={"hour_scores": {"7": 10.0, "8": 20.0, "10": 90.0}},
                confidence=0.85,
            )
            recalled = await self.mm.recall(sid, "履约 热力图", top_k=5)

        arb = self.mm.arbitrate_conflict("明早7点学习算法", recalled)
        self.assertTrue(arb["override_applied"])
        self.assertTrue(arb["allow_override"])
        self.assertIn("07:00", arb["warning"])
        self.assertEqual(len(arb["conflicting_memories"]), 1)

        # CRUD: list / toggle_pin / delete
        items = await self.mm.list_memories(sender_id=sid)
        self.assertEqual(len(items), 1)
        toggled = await self.mm.toggle_pin(mem.id, True)
        self.assertIsNotNone(toggled)
        self.assertTrue(toggled["pinned"])

        deleted = await self.mm.delete_memory(mem.id)
        self.assertTrue(deleted)
        self.assertEqual(await self.mm.list_memories(sender_id=sid), [])
        with patch("backend.agent.memory.llm_client.embed_texts", AsyncMock(return_value=[])):
            self.assertEqual(await self.mm.recall(sid, "履约", top_k=5), [])


if __name__ == "__main__":
    unittest.main()
