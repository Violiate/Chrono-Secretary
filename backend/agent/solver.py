"""Neuro-Symbolic CP-SAT 日程规划与 UNSAT 归因求解器。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import json
import logging
import math
import time
from typing import Any, Optional

from ortools.sat.python import cp_model
from pydantic import ValidationError

from backend.agent.llm_client import llm_client
from backend.core.database import as_naive_datetime
from backend.core.schemas import (
    CalendarBusySlot,
    ConflictAttribution,
    ScheduledPlacement,
    SchedulingProblemSpec,
    SolverBlockSpec,
    SolverResult,
)

logger = logging.getLogger(__name__)

SLOT_MINUTES = 15
_BASE_PRIORITY_WEIGHT = 50000
_ENERGY_WEIGHT_SCALE = 10
_HIGH_FOCUS_BUFFER_PENALTY = 300
_PERTURBATION_BASE_PENALTY = 3500
_PERTURBATION_SHIFT_PENALTY = 10
_HIGH_FOCUS_GAP_SLOTS = 2  # 30 分钟休息缓冲


def _align_floor_15(dt: datetime) -> datetime:
    dt = dt.replace(second=0, microsecond=0)
    floored_min = (dt.minute // SLOT_MINUTES) * SLOT_MINUTES
    return dt.replace(minute=floored_min)


def _dt_to_slot_floor(dt: datetime, origin: datetime) -> int:
    delta_secs = (dt - origin).total_seconds()
    return int(math.floor(delta_secs / (SLOT_MINUTES * 60.0)))


def _dt_to_slot_ceil(dt: datetime, origin: datetime) -> int:
    delta_secs = (dt - origin).total_seconds()
    return int(math.ceil(delta_secs / (SLOT_MINUTES * 60.0)))


def _slot_to_dt(slot: int, origin: datetime) -> datetime:
    return origin + timedelta(minutes=slot * SLOT_MINUTES)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _free_slots_in_range(
    blocked: list[tuple[int, int]], start_slot: int, end_slot: int
) -> int:
    if end_slot <= start_slot:
        return 0
    total = end_slot - start_slot
    occupied = 0
    for bs, be in blocked:
        overlap_s = max(start_slot, bs)
        overlap_e = min(end_slot, be)
        if overlap_e > overlap_s:
            occupied += overlap_e - overlap_s
    return max(0, total - occupied)


class _ExpandedBlock:
    __slots__ = (
        "sub_id",
        "source_task_key",
        "title",
        "duration_slots",
        "earliest_slot",
        "latest_end_slot",
        "priority",
        "focus_level",
        "depends_on",
        "existing_task_id",
        "movable",
        "original_slot",
        "original_dt",
        "possible",
    )

    def __init__(
        self,
        *,
        sub_id: str,
        source_task_key: str,
        title: str,
        duration_slots: int,
        earliest_slot: int,
        latest_end_slot: int,
        priority: int,
        focus_level: int,
        depends_on: list[str],
        existing_task_id: Optional[int],
        movable: bool,
        original_slot: Optional[int],
        original_dt: Optional[datetime],
    ) -> None:
        self.sub_id = sub_id
        self.source_task_key = source_task_key
        self.title = title
        self.duration_slots = duration_slots
        self.earliest_slot = earliest_slot
        self.latest_end_slot = latest_end_slot
        self.priority = priority
        self.focus_level = focus_level
        self.depends_on = depends_on
        self.existing_task_id = existing_task_id
        self.movable = movable
        self.original_slot = original_slot
        self.original_dt = original_dt
        self.possible = (earliest_slot + duration_slots) <= latest_end_slot


class NeuroSymbolicSolver:
    """基于 OR-Tools CP-SAT 的神经符号日程求解器。"""

    def __init__(self, max_solve_seconds: float = 5.0) -> None:
        self.max_solve_seconds = max(0.5, float(max_solve_seconds))

    # ------------------------------------------------------------------ #
    # 领域不变量校验
    # ------------------------------------------------------------------ #
    def validate_problem_spec(
        self, spec: SchedulingProblemSpec, *, require_tasks: bool = False
    ) -> list[str]:
        errors: list[str] = []
        win_start = as_naive_datetime(spec.window_start)
        win_end = as_naive_datetime(spec.window_end)
        if win_start is None or win_end is None:
            errors.append("window_start 和 window_end 必须是合法时间。")
            return errors
        if win_end <= win_start:
            errors.append("window_end 必须晚于 window_start。")

        if require_tasks and not spec.tasks:
            errors.append("tasks 不能为空，至少需要包含一个待规划任务。")

        seen_ids: set[str] = set()
        for t in spec.tasks:
            if not t.block_id or not t.block_id.strip():
                errors.append("存在空的 block_id。")
            elif t.block_id in seen_ids:
                errors.append(f"block_id 重复: {t.block_id}")
            seen_ids.add(t.block_id)

            if t.duration_minutes <= 0:
                errors.append(f"任务 {t.block_id} 的 duration_minutes 必须大于 0。")
            if t.earliest_start and t.deadline:
                es = as_naive_datetime(t.earliest_start)
                dl = as_naive_datetime(t.deadline)
                if es is not None and dl is not None and dl <= es:
                    errors.append(f"任务 {t.block_id} 的 deadline 必须晚于 earliest_start。")
                elif es is not None and dl is not None:
                    avail_mins = (dl - es).total_seconds() / 60.0
                    if avail_mins < t.duration_minutes:
                        errors.append(
                            f"任务 {t.block_id} 的 [earliest_start, deadline] 窗口不足以容纳 {t.duration_minutes} 分钟。"
                        )

        # 依赖存在性与无环检测 (DFS 3-color)
        adj: dict[str, list[str]] = {}
        for t in spec.tasks:
            deps: list[str] = []
            for dep in t.depends_on:
                if dep == t.block_id:
                    errors.append(f"任务 {t.block_id} 不能依赖自身。")
                elif dep not in seen_ids:
                    errors.append(f"任务 {t.block_id} 引用了不存在的前置任务 {dep}。")
                else:
                    deps.append(dep)
            adj[t.block_id] = deps

        color: dict[str, int] = {}

        def _has_cycle(node: str) -> bool:
            state = color.get(node, 0)
            if state == 1:
                return True
            if state == 2:
                return False
            color[node] = 1
            for nxt in adj.get(node, []):
                if _has_cycle(nxt):
                    return True
            color[node] = 2
            return False

        for bid in seen_ids:
            if color.get(bid, 0) == 0 and _has_cycle(bid):
                errors.append(f"任务依赖关系存在循环依赖（涉及 {bid}）。")
                break

        return errors

    # ------------------------------------------------------------------ #
    # 离散化与任务拆分
    # ------------------------------------------------------------------ #
    def _build_blocked_intervals(
        self, spec: SchedulingProblemSpec, origin: datetime, horizon_slots: int
    ) -> list[tuple[int, int]]:
        win_start = as_naive_datetime(spec.window_start) or origin
        win_end = as_naive_datetime(spec.window_end) or _slot_to_dt(horizon_slots, origin)
        raw_blocked: list[tuple[int, int]] = []

        # 对齐到 15 分钟网格前，若 window_start 在网格中间，屏蔽 [origin, window_start)
        min_valid_slot = max(0, _dt_to_slot_ceil(win_start, origin))
        if min_valid_slot > 0:
            raw_blocked.append((0, min(horizon_slots, min_valid_slot)))

        # 外部 / 固定日程占用的时间段
        for busy in spec.fixed_busy_slots:
            if (busy.status or "").lower() == "cancelled":
                continue
            b_start = as_naive_datetime(busy.start_time)
            b_end = as_naive_datetime(busy.end_time)
            if b_start is None or b_end is None or b_end <= b_start:
                continue
            if b_end <= win_start or b_start >= win_end:
                continue
            s_slot = max(0, _dt_to_slot_floor(b_start, origin))
            e_slot = min(horizon_slots, _dt_to_slot_ceil(b_end, origin))
            if e_slot > s_slot:
                raw_blocked.append((s_slot, e_slot))

        # 夜间睡眠禁区
        if not spec.allow_sleep_override and spec.sleep_start_hour != spec.sleep_end_hour:
            day_cursor = (origin - timedelta(days=1)).date()
            end_date = (win_end + timedelta(days=1)).date()
            while day_cursor <= end_date:
                base_day = datetime(day_cursor.year, day_cursor.month, day_cursor.day)
                if spec.sleep_start_hour > spec.sleep_end_hour:
                    s_dt = base_day.replace(hour=spec.sleep_start_hour, minute=0)
                    e_dt = (base_day + timedelta(days=1)).replace(
                        hour=spec.sleep_end_hour, minute=0
                    )
                else:
                    s_dt = base_day.replace(hour=spec.sleep_start_hour, minute=0)
                    e_dt = base_day.replace(hour=spec.sleep_end_hour, minute=0)

                if e_dt > origin and s_dt < win_end:
                    s_slot = max(0, _dt_to_slot_floor(s_dt, origin))
                    e_slot = min(horizon_slots, _dt_to_slot_ceil(e_dt, origin))
                    if e_slot > s_slot:
                        raw_blocked.append((s_slot, e_slot))
                day_cursor += timedelta(days=1)

        return _merge_intervals(raw_blocked)

    def _expand_tasks(
        self,
        spec: SchedulingProblemSpec,
        origin: datetime,
        horizon_slots: int,
    ) -> tuple[list[_ExpandedBlock], dict[str, list[_ExpandedBlock]]]:
        win_start = as_naive_datetime(spec.window_start) or origin
        min_valid_slot = max(0, _dt_to_slot_ceil(win_start, origin))

        # 1. 先计算每个原始任务的分块数，构建依赖尾块映射
        task_parts_raw: dict[str, list[int]] = {}
        for task in spec.tasks:
            total_slots = max(1, int(math.ceil(task.duration_minutes / SLOT_MINUTES)))
            if task.splittable and task.duration_minutes > task.chunk_minutes:
                chunk_slots_max = max(1, int(task.chunk_minutes // SLOT_MINUTES))
                parts: list[int] = []
                rem = total_slots
                while rem > 0:
                    take = min(chunk_slots_max, rem)
                    parts.append(take)
                    rem -= take
                task_parts_raw[task.block_id] = parts
            else:
                task_parts_raw[task.block_id] = [total_slots]

        last_sub_id: dict[str, str] = {}
        for task in spec.tasks:
            parts = task_parts_raw[task.block_id]
            if len(parts) == 1:
                last_sub_id[task.block_id] = task.block_id
            else:
                last_sub_id[task.block_id] = f"{task.block_id}__part{len(parts)}"

        blocks: list[_ExpandedBlock] = []
        by_task: dict[str, list[_ExpandedBlock]] = {}

        for task in spec.tasks:
            parts = task_parts_raw[task.block_id]
            orig_dt = as_naive_datetime(task.earliest_start)
            dl_dt = as_naive_datetime(task.deadline)

            if task.existing_task_id is not None and task.movable:
                # 已有可移动任务：earliest_start 记录原时间锚点，允许在窗口内前后移动
                earliest_slot = min_valid_slot
                orig_slot = (
                    _dt_to_slot_floor(orig_dt, origin) if orig_dt is not None else None
                )
            else:
                earliest_slot = min_valid_slot
                if orig_dt is not None:
                    earliest_slot = max(earliest_slot, _dt_to_slot_ceil(orig_dt, origin))
                orig_slot = (
                    _dt_to_slot_floor(orig_dt, origin) if orig_dt is not None else None
                )

            latest_end_slot = horizon_slots
            if dl_dt is not None:
                latest_end_slot = min(latest_end_slot, _dt_to_slot_floor(dl_dt, origin))

            sub_list: list[_ExpandedBlock] = []
            prev_sub_id: Optional[str] = None
            for idx, dur_slots in enumerate(parts):
                if len(parts) == 1:
                    sub_id = task.block_id
                    sub_title = task.title
                else:
                    sub_id = f"{task.block_id}__part{idx + 1}"
                    sub_title = f"{task.title} (Part {idx + 1}/{len(parts)})"

                if idx == 0:
                    deps = [
                        last_sub_id[d] for d in task.depends_on if d in last_sub_id
                    ]
                    sub_orig_slot = orig_slot
                    sub_orig_dt = orig_dt
                else:
                    deps = [prev_sub_id] if prev_sub_id else []
                    sub_orig_slot = None
                    sub_orig_dt = None

                eb = _ExpandedBlock(
                    sub_id=sub_id,
                    source_task_key=task.block_id,
                    title=sub_title,
                    duration_slots=dur_slots,
                    earliest_slot=earliest_slot,
                    latest_end_slot=latest_end_slot,
                    priority=task.priority,
                    focus_level=task.focus_level,
                    depends_on=deps,
                    existing_task_id=task.existing_task_id,
                    movable=task.movable,
                    original_slot=sub_orig_slot,
                    original_dt=sub_orig_dt,
                )
                blocks.append(eb)
                sub_list.append(eb)
                prev_sub_id = sub_id

            by_task[task.block_id] = sub_list

        return blocks, by_task

    def _slot_energy_array(
        self, spec: SchedulingProblemSpec, origin: datetime, horizon_slots: int
    ) -> list[int]:
        if not spec.slot_energy_weights:
            return []
        weights: list[int] = []
        for s in range(max(1, horizon_slots)):
            dt = _slot_to_dt(s, origin)
            raw_w = spec.slot_energy_weights.get(dt.hour)
            if raw_w is None:
                raw_w = spec.slot_energy_weights.get(str(dt.hour), 50.0)  # type: ignore[arg-type]
            try:
                val = float(raw_w)
            except (TypeError, ValueError):
                val = 50.0
            val = max(0.0, min(100.0, val))
            weights.append(int(round(val)))
        return weights

    # ------------------------------------------------------------------ #
    # CP-SAT 构建与求解
    # ------------------------------------------------------------------ #
    def _run_cp_model(
        self,
        spec: SchedulingProblemSpec,
        blocks: list[_ExpandedBlock],
        by_task: dict[str, list[_ExpandedBlock]],
        blocked_intervals: list[tuple[int, int]],
        origin: datetime,
        horizon_slots: int,
        *,
        strict: bool,
        include_soft: bool = True,
    ) -> tuple[cp_model.CpSolver, int, dict[str, Any]]:
        model = cp_model.CpModel()
        intervals: list[cp_model.IntervalVar] = []

        for idx, (bs, be) in enumerate(blocked_intervals):
            intervals.append(model.NewFixedSizeIntervalVar(bs, be - bs, f"fixed_{idx}"))

        task_scheduled: dict[str, cp_model.IntVar] = {}
        for task in spec.tasks:
            if strict:
                var = model.NewConstant(1)
            else:
                var = model.NewBoolVar(f"t_sched_{task.block_id}")
            task_scheduled[task.block_id] = var

        start_vars: dict[str, cp_model.IntVar] = {}
        end_vars: dict[str, cp_model.IntVar] = {}
        block_sched_vars: dict[str, cp_model.IntVar] = {}

        # 若某逻辑任务存在任一不可能放下的子块
        impossible_tasks: set[str] = {
            b.source_task_key for b in blocks if not b.possible
        }
        if strict and impossible_tasks:
            # 严格模式下直接短路判定 INFEASIBLE
            solver = cp_model.CpSolver()
            return solver, cp_model.INFEASIBLE, {}

        for task_id in impossible_tasks:
            model.Add(task_scheduled[task_id] == 0)

        energy_array = (
            self._slot_energy_array(spec, origin, horizon_slots)
            if (strict and include_soft)
            else []
        )
        has_energy = bool(energy_array)

        objective_terms: list[cp_model.LinearExpr] = []

        for b in blocks:
            t_var = task_scheduled[b.source_task_key]
            block_sched_vars[b.sub_id] = t_var
            if not b.possible:
                continue

            max_start = b.latest_end_slot - b.duration_slots
            s_var = model.NewIntVar(b.earliest_slot, max_start, f"s_{b.sub_id}")
            e_var = model.NewIntVar(
                b.earliest_slot + b.duration_slots, b.latest_end_slot, f"e_{b.sub_id}"
            )
            model.Add(e_var == s_var + b.duration_slots)

            if strict:
                iv = model.NewIntervalVar(s_var, b.duration_slots, e_var, f"iv_{b.sub_id}")
            else:
                iv = model.NewOptionalIntervalVar(
                    s_var, b.duration_slots, e_var, t_var, f"iv_{b.sub_id}"
                )
            intervals.append(iv)
            start_vars[b.sub_id] = s_var
            end_vars[b.sub_id] = e_var

            # 不可移动的已有任务必须锁定在原槽位
            if (
                b.existing_task_id is not None
                and not b.movable
                and b.original_slot is not None
            ):
                if b.earliest_slot <= b.original_slot <= max_start:
                    if strict:
                        model.Add(s_var == b.original_slot)
                    else:
                        model.Add(s_var == b.original_slot).OnlyEnforceIf(t_var)
                else:
                    if strict:
                        solver = cp_model.CpSolver()
                        return solver, cp_model.INFEASIBLE, {}
                    model.Add(t_var == 0)

            # 1) 调度收益（Phase 2 决定哪些任务保留）
            if not strict:
                objective_terms.append(
                    t_var * (b.priority * b.duration_slots * _BASE_PRIORITY_WEIGHT)
                )

            # 2) 精力曲线权重奖励
            if has_energy:
                e_score = model.NewIntVar(0, 100, f"es_{b.sub_id}")
                model.AddElement(s_var, energy_array, e_score)
                if strict:
                    objective_terms.append(e_score * (b.focus_level * _ENERGY_WEIGHT_SCALE))
                else:
                    # 仅当任务被调度时生效
                    weighted_e = model.NewIntVar(
                        0, 100 * b.focus_level * _ENERGY_WEIGHT_SCALE, f"we_{b.sub_id}"
                    )
                    model.Add(
                        weighted_e == e_score * (b.focus_level * _ENERGY_WEIGHT_SCALE)
                    ).OnlyEnforceIf(t_var)
                    model.Add(weighted_e == 0).OnlyEnforceIf(t_var.Not())
                    objective_terms.append(weighted_e)

            # 3) 已有可移动任务的扰动惩罚
            if (
                include_soft
                and b.existing_task_id is not None
                and b.movable
                and b.original_slot is not None
                and b.earliest_slot <= b.original_slot <= max_start
            ):
                moved = model.NewBoolVar(f"moved_{b.sub_id}")
                if strict:
                    model.Add(s_var != b.original_slot).OnlyEnforceIf(moved)
                    model.Add(s_var == b.original_slot).OnlyEnforceIf(moved.Not())
                else:
                    model.Add(s_var != b.original_slot).OnlyEnforceIf([moved, t_var])
                    model.Add(s_var == b.original_slot).OnlyEnforceIf([moved.Not(), t_var])
                    model.Add(moved == 0).OnlyEnforceIf(t_var.Not())
                objective_terms.append(-moved * _PERTURBATION_BASE_PENALTY)

                dist = model.NewIntVar(0, max(1, horizon_slots), f"dist_{b.sub_id}")
                diff = model.NewIntVar(-horizon_slots, horizon_slots, f"diff_{b.sub_id}")
                model.Add(diff == s_var - b.original_slot)
                model.AddAbsEquality(dist, diff)
                if not strict:
                    dist_active = model.NewIntVar(0, max(1, horizon_slots), f"da_{b.sub_id}")
                    model.Add(dist_active == dist).OnlyEnforceIf(t_var)
                    model.Add(dist_active == 0).OnlyEnforceIf(t_var.Not())
                    objective_terms.append(-dist_active * _PERTURBATION_SHIFT_PENALTY)
                else:
                    objective_terms.append(-dist * _PERTURBATION_SHIFT_PENALTY)

        # 硬约束：零重叠
        model.AddNoOverlap(intervals)

        # 冗余线性容量割平面（加速 Phase 2 松弛求解证明最优性，不改变可行域）
        if not strict and spec.tasks:
            min_valid_slot = max(
                0, _dt_to_slot_ceil(as_naive_datetime(spec.window_start) or origin, origin)
            )
            task_slot_totals = {
                t.block_id: sum(b.duration_slots for b in by_task.get(t.block_id, []))
                for t in spec.tasks
            }
            total_free = _free_slots_in_range(blocked_intervals, min_valid_slot, horizon_slots)
            model.Add(
                sum(task_scheduled[t.block_id] * task_slot_totals[t.block_id] for t in spec.tasks)
                <= total_free
            )
            distinct_dls = sorted(
                {
                    min(b.latest_end_slot for b in by_task.get(t.block_id, []))
                    for t in spec.tasks
                    if by_task.get(t.block_id)
                }
            )
            for dl_slot in distinct_dls:
                if dl_slot > min_valid_slot:
                    dl_free = _free_slots_in_range(blocked_intervals, min_valid_slot, dl_slot)
                    bounded_tasks = [
                        t
                        for t in spec.tasks
                        if by_task.get(t.block_id)
                        and max(b.latest_end_slot for b in by_task[t.block_id]) <= dl_slot
                        and min(b.earliest_slot for b in by_task[t.block_id]) >= min_valid_slot
                    ]
                    if bounded_tasks:
                        model.Add(
                            sum(
                                task_scheduled[t.block_id] * task_slot_totals[t.block_id]
                                for t in bounded_tasks
                            )
                            <= dl_free
                        )

        # 硬约束：依赖先后顺序
        block_by_sub = {b.sub_id: b for b in blocks}
        for b in blocks:
            if not b.possible:
                continue
            b_sched = block_sched_vars[b.sub_id]
            for dep_sub_id in b.depends_on:
                dep_block = block_by_sub.get(dep_sub_id)
                if dep_block is None or not dep_block.possible:
                    if strict:
                        solver = cp_model.CpSolver()
                        return solver, cp_model.INFEASIBLE, {}
                    model.Add(b_sched == 0)
                    continue
                d_sched = block_sched_vars[dep_sub_id]
                if strict:
                    model.Add(start_vars[b.sub_id] >= end_vars[dep_sub_id])
                else:
                    model.Add(b_sched <= d_sched)
                    model.Add(start_vars[b.sub_id] >= end_vars[dep_sub_id]).OnlyEnforceIf(
                        [b_sched, d_sched]
                    )

        # 软目标：连续高专注任务（focus_level >= 3）间隔不足 2 个槽位（30 分钟）施加惩罚
        high_focus_blocks = [b for b in blocks if b.possible and b.focus_level >= 3]
        if strict and include_soft and len(high_focus_blocks) >= 2 and len(high_focus_blocks) <= 24:
            for i in range(len(high_focus_blocks)):
                bi = high_focus_blocks[i]
                for j in range(i + 1, len(high_focus_blocks)):
                    bj = high_focus_blocks[j]
                    si, ei = start_vars[bi.sub_id], end_vars[bi.sub_id]
                    sj, ej = start_vars[bj.sub_id], end_vars[bj.sub_id]
                    close_ij = model.NewBoolVar(f"hf_close_{i}_{j}")
                    i_before_j_ok = model.NewBoolVar(f"hf_ibj_{i}_{j}")
                    j_before_i_ok = model.NewBoolVar(f"hf_jbi_{i}_{j}")
                    model.Add(ei + _HIGH_FOCUS_GAP_SLOTS <= sj).OnlyEnforceIf(i_before_j_ok)
                    model.Add(ej + _HIGH_FOCUS_GAP_SLOTS <= si).OnlyEnforceIf(j_before_i_ok)
                    if strict:
                        model.AddBoolOr([i_before_j_ok, j_before_i_ok, close_ij])
                    else:
                        ti = block_sched_vars[bi.sub_id]
                        tj = block_sched_vars[bj.sub_id]
                        model.AddBoolOr([i_before_j_ok, j_before_i_ok, close_ij]).OnlyEnforceIf(
                            [ti, tj]
                        )
                        model.Add(close_ij == 0).OnlyEnforceIf(ti.Not())
                        model.Add(close_ij == 0).OnlyEnforceIf(tj.Not())
                    objective_terms.append(-close_ij * _HIGH_FOCUS_BUFFER_PENALTY)

        if objective_terms:
            model.Maximize(sum(objective_terms))

        solver = cp_model.CpSolver()
        if strict:
            if not include_soft:
                solver.parameters.max_time_in_seconds = self.max_solve_seconds
            elif len(blocks) > 10:
                solver.parameters.max_time_in_seconds = min(0.3, self.max_solve_seconds)
                solver.parameters.relative_gap_limit = 0.05
            elif len(blocks) > 8:
                solver.parameters.max_time_in_seconds = min(0.8, self.max_solve_seconds)
                solver.parameters.relative_gap_limit = 0.05
            else:
                solver.parameters.max_time_in_seconds = self.max_solve_seconds
        else:
            solver.parameters.max_time_in_seconds = min(0.35, self.max_solve_seconds)
            solver.parameters.relative_gap_limit = 0.05
        solver.parameters.num_search_workers = 1
        status = solver.Solve(model)

        meta = {
            "task_scheduled": task_scheduled,
            "start_vars": start_vars,
            "end_vars": end_vars,
        }
        return solver, status, meta

    def _build_placements(
        self,
        solver: cp_model.CpSolver,
        blocks: list[_ExpandedBlock],
        meta: dict[str, Any],
        origin: datetime,
        *,
        strict: bool,
    ) -> list[ScheduledPlacement]:
        start_vars = meta.get("start_vars", {})
        task_scheduled = meta.get("task_scheduled", {})
        placements: list[ScheduledPlacement] = []

        for b in blocks:
            if not b.possible or b.sub_id not in start_vars:
                continue
            if not strict and solver.Value(task_scheduled[b.source_task_key]) == 0:
                continue
            s_slot = int(solver.Value(start_vars[b.sub_id]))
            e_slot = s_slot + b.duration_slots
            s_dt = _slot_to_dt(s_slot, origin)
            e_dt = _slot_to_dt(e_slot, origin)
            moved = bool(
                b.existing_task_id is not None
                and b.original_dt is not None
                and s_dt != b.original_dt
            )
            placements.append(
                ScheduledPlacement(
                    block_id=b.sub_id,
                    source_task_key=b.source_task_key,
                    title=b.title,
                    start_time=s_dt,
                    end_time=e_dt,
                    duration_minutes=b.duration_slots * SLOT_MINUTES,
                    priority=b.priority,
                    focus_level=b.focus_level,
                    existing_task_id=b.existing_task_id,
                    moved_from_original=moved,
                )
            )

        placements.sort(key=lambda p: (p.start_time, p.end_time, p.block_id))
        return placements

    def _build_conflict_attribution(
        self,
        spec: SchedulingProblemSpec,
        blocks: list[_ExpandedBlock],
        by_task: dict[str, list[_ExpandedBlock]],
        blocked_intervals: list[tuple[int, int]],
        origin: datetime,
        horizon_slots: int,
        dropped_task_ids: list[str],
    ) -> ConflictAttribution:
        win_start = as_naive_datetime(spec.window_start) or origin
        win_end = as_naive_datetime(spec.window_end) or _slot_to_dt(horizon_slots, origin)
        min_valid_slot = max(0, _dt_to_slot_ceil(win_start, origin))

        # 计算各逻辑任务的离散需求分钟数
        task_req_minutes: dict[str, int] = {}
        for task in spec.tasks:
            sub_list = by_task.get(task.block_id, [])
            task_req_minutes[task.block_id] = sum(
                b.duration_slots * SLOT_MINUTES for b in sub_list
            )
        total_required_minutes = sum(task_req_minutes.values())

        # 计算有效窗口 [min(earliest_start), min(max_deadline, window_end)] 的可用分钟数
        valid_es_slots = [
            b.earliest_slot for b in blocks if b.earliest_slot >= min_valid_slot
        ]
        effective_start_slot = (
            min(valid_es_slots) if valid_es_slots else min_valid_slot
        )

        deadlines = [
            as_naive_datetime(t.deadline) for t in spec.tasks if t.deadline is not None
        ]
        valid_deadlines = [d for d in deadlines if d is not None]
        if valid_deadlines and len(valid_deadlines) == len(spec.tasks):
            effective_end_dt = min(win_end, max(valid_deadlines))
        else:
            effective_end_dt = win_end

        if effective_end_dt <= win_start:
            effective_end_slot = effective_start_slot
        else:
            effective_end_slot = min(
                horizon_slots,
                max(effective_start_slot, _dt_to_slot_floor(effective_end_dt, origin)),
            )

        avail_slots = _free_slots_in_range(
            blocked_intervals, effective_start_slot, effective_end_slot
        )
        total_available_minutes = avail_slots * SLOT_MINUTES
        global_deficit = max(0, total_required_minutes - total_available_minutes)

        dropped_set = set(dropped_task_ids)
        dropped_tasks = [t for t in spec.tasks if t.block_id in dropped_set]
        dropped_minutes = sum(task_req_minutes[t.block_id] for t in dropped_tasks)

        # 扫描所有任务 [earliest_slot, latest_end_slot] 组合子窗口，找出最大容量缺口
        max_sub_deficit = 0
        candidate_starts = sorted(
            {min_valid_slot} | {max(min_valid_slot, b.earliest_slot) for b in blocks}
        )
        candidate_ends = sorted(
            {horizon_slots} | {min(horizon_slots, b.latest_end_slot) for b in blocks}
        )
        for es_slot in candidate_starts:
            for dl_slot in candidate_ends:
                if dl_slot <= es_slot:
                    continue
                req_in_sub = sum(
                    b.duration_slots * SLOT_MINUTES
                    for b in blocks
                    if b.earliest_slot >= es_slot and b.latest_end_slot <= dl_slot
                )
                if req_in_sub <= 0:
                    continue
                avail_in_sub = (
                    _free_slots_in_range(blocked_intervals, es_slot, dl_slot)
                    * SLOT_MINUTES
                )
                max_sub_deficit = max(max_sub_deficit, req_in_sub - avail_in_sub)

        # 覆盖单个块自身窗口 [earliest_slot, latest_end_slot] 不可行的情况
        for b in blocks:
            if not b.possible:
                free_self = (
                    _free_slots_in_range(
                        blocked_intervals,
                        max(min_valid_slot, b.earliest_slot),
                        min(horizon_slots, b.latest_end_slot),
                    )
                    * SLOT_MINUTES
                )
                max_sub_deficit = max(
                    max_sub_deficit, b.duration_slots * SLOT_MINUTES - free_self
                )

        if global_deficit > 0 or max_sub_deficit > 0:
            deficit_minutes = max(global_deficit, max_sub_deficit)
        else:
            deficit_minutes = dropped_minutes

        if not dropped_tasks and spec.tasks:
            # 保底将优先级最低的任务作为冲突核心
            lowest = min(spec.tasks, key=lambda t: (t.priority, -task_req_minutes[t.block_id]))
            dropped_tasks = [lowest]
            dropped_minutes = task_req_minutes[lowest.block_id]

        minimal_conflict_set = [t.block_id for t in dropped_tasks]
        dropped_titles = "、".join(t.title for t in dropped_tasks[:3])

        # 构造 2-3 个可执行的权衡选项
        options: list[dict[str, Any]] = [
            {
                "id": "opt_defer_lowest",
                "label": f"顺延/放弃低优先级任务（{dropped_titles}）",
                "summary": f"将冲突集合中优先级较低的 {len(dropped_tasks)} 项任务移出当前窗口，释放 {dropped_minutes} 分钟，保证高优先级 DDL 准时完成。",
                "drop_or_defer_ids": list(minimal_conflict_set),
                "recovered_minutes": dropped_minutes,
            },
            {
                "id": "opt_extend_or_compress",
                "label": "延长可用时段或压缩任务时长",
                "summary": f"将规划截止窗口延后或开启夜间加班/压缩任务估算，需额外补足约 {max(deficit_minutes, SLOT_MINUTES)} 分钟空闲预算。",
                "drop_or_defer_ids": [],
                "recovered_minutes": max(deficit_minutes, SLOT_MINUTES),
            },
        ]

        movable_existing = [
            t for t in spec.tasks if t.existing_task_id is not None and t.movable
        ]
        if movable_existing:
            movable_ids = [t.block_id for t in movable_existing]
            movable_mins = sum(task_req_minutes[t.block_id] for t in movable_existing)
            options.append(
                {
                    "id": "opt_reschedule_movable",
                    "label": "重排已有可移动日程腾出连续空档",
                    "summary": f"调整已有弹性日程（{'、'.join(t.title for t in movable_existing[:2])}）到次日或非高峰时段，可腾出 {movable_mins} 分钟。",
                    "drop_or_defer_ids": movable_ids,
                    "recovered_minutes": movable_mins,
                }
            )
        else:
            # 补充第三个拆解/降级选项
            splittable_candidates = sorted(
                spec.tasks,
                key=lambda t: (t.priority, -task_req_minutes[t.block_id]),
            )
            split_target = splittable_candidates[0]
            half_mins = max(
                SLOT_MINUTES,
                (task_req_minutes[split_target.block_id] // (2 * SLOT_MINUTES))
                * SLOT_MINUTES,
            )
            options.append(
                {
                    "id": "opt_split_partial",
                    "label": f"将「{split_target.title}」拆分为 15 分钟破冰微步骤",
                    "summary": f"当前窗口仅先完成「{split_target.title}」的 {SLOT_MINUTES} 分钟核心起步部分，其余 {max(0, task_req_minutes[split_target.block_id] - SLOT_MINUTES)} 分钟延后至下一空闲日。",
                    "drop_or_defer_ids": [split_target.block_id],
                    "recovered_minutes": max(SLOT_MINUTES, half_mins),
                }
            )

        return ConflictAttribution(
            deficit_minutes=deficit_minutes,
            total_required_minutes=total_required_minutes,
            total_available_minutes=total_available_minutes,
            minimal_conflict_set=minimal_conflict_set,
            tradeoff_options=options,
        )

    def _has_capacity_conflict(
        self,
        blocks: list[_ExpandedBlock],
        blocked_intervals: list[tuple[int, int]],
        min_valid_slot: int,
        horizon_slots: int,
    ) -> bool:
        if any(not b.possible for b in blocks):
            return True
        if not blocks:
            return False
        total_req = sum(b.duration_slots for b in blocks)
        total_free = _free_slots_in_range(blocked_intervals, min_valid_slot, horizon_slots)
        if total_req > total_free:
            return True
        starts = sorted({b.earliest_slot for b in blocks})
        ends = sorted({b.latest_end_slot for b in blocks})
        for es in starts:
            for dl in ends:
                if dl <= es:
                    continue
                req = sum(
                    b.duration_slots
                    for b in blocks
                    if b.earliest_slot >= es and b.latest_end_slot <= dl
                )
                if req > _free_slots_in_range(blocked_intervals, es, dl):
                    return True
        return False

    # ------------------------------------------------------------------ #
    # 对外求解入口
    # ------------------------------------------------------------------ #
    def solve(self, spec: SchedulingProblemSpec) -> SolverResult:
        started = time.perf_counter()
        errors = self.validate_problem_spec(spec, require_tasks=False)
        if errors:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SolverResult(
                status="ERROR",
                solve_time_ms=elapsed,
                error_message="; ".join(errors),
            )

        if not spec.tasks:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SolverResult(status="OPTIMAL", solve_time_ms=elapsed, placements=[])

        win_start = as_naive_datetime(spec.window_start)
        win_end = as_naive_datetime(spec.window_end)
        assert win_start is not None and win_end is not None

        origin = _align_floor_15(win_start)
        horizon_slots = int((win_end - origin).total_seconds() // (SLOT_MINUTES * 60))
        if horizon_slots <= 0:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SolverResult(
                status="INFEASIBLE",
                solve_time_ms=elapsed,
                conflict=ConflictAttribution(
                    deficit_minutes=sum(t.duration_minutes for t in spec.tasks),
                    total_required_minutes=sum(t.duration_minutes for t in spec.tasks),
                    total_available_minutes=0,
                    minimal_conflict_set=[t.block_id for t in spec.tasks],
                    tradeoff_options=[
                        {
                            "id": "opt_extend_window",
                            "label": "扩大规划时间窗口",
                            "summary": "当前规划窗口不足 15 分钟，请延后 window_end。",
                            "drop_or_defer_ids": [],
                            "recovered_minutes": 60,
                        },
                        {
                            "id": "opt_defer_all",
                            "label": "暂缓全部任务至明日",
                            "summary": "将当前任务延后到明日空闲时段处理。",
                            "drop_or_defer_ids": [t.block_id for t in spec.tasks],
                            "recovered_minutes": sum(t.duration_minutes for t in spec.tasks),
                        },
                    ],
                ),
            )

        blocked_intervals = self._build_blocked_intervals(spec, origin, horizon_slots)
        blocks, by_task = self._expand_tasks(spec, origin, horizon_slots)
        min_valid_slot = max(0, _dt_to_slot_ceil(win_start, origin))

        # Phase 1：严格全量求解（先做区间容量下界快筛，避免明显过载场景无效枚举）
        if self._has_capacity_conflict(blocks, blocked_intervals, min_valid_slot, horizon_slots):
            status = cp_model.INFEASIBLE
            cp_solver = cp_model.CpSolver()
            meta = {}
        else:
            cp_solver, status, meta = self._run_cp_model(
                spec,
                blocks,
                by_task,
                blocked_intervals,
                origin,
                horizon_slots,
                strict=True,
                include_soft=True,
            )
            if status == cp_model.UNKNOWN:
                cp_solver, status, meta = self._run_cp_model(
                    spec,
                    blocks,
                    by_task,
                    blocked_intervals,
                    origin,
                    horizon_slots,
                    strict=True,
                    include_soft=False,
                )

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            placements = self._build_placements(
                cp_solver, blocks, meta, origin, strict=True
            )
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SolverResult(
                status="OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE",
                solve_time_ms=elapsed,
                placements=placements,
                objective_value=float(cp_solver.ObjectiveValue()),
            )

        # Phase 2：松弛变量最小冲突核归因
        relaxed_solver, relaxed_status, relaxed_meta = self._run_cp_model(
            spec, blocks, by_task, blocked_intervals, origin, horizon_slots, strict=False
        )
        dropped_ids: list[str] = []
        partial_placements: list[ScheduledPlacement] = []
        if relaxed_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            task_sched = relaxed_meta.get("task_scheduled", {})
            for t in spec.tasks:
                if relaxed_solver.Value(task_sched[t.block_id]) == 0:
                    dropped_ids.append(t.block_id)
            partial_placements = self._build_placements(
                relaxed_solver, blocks, relaxed_meta, origin, strict=False
            )
            if not dropped_ids:
                elapsed = round((time.perf_counter() - started) * 1000.0, 2)
                return SolverResult(
                    status="FEASIBLE",
                    solve_time_ms=elapsed,
                    placements=partial_placements,
                    objective_value=float(relaxed_solver.ObjectiveValue()),
                )
        else:
            dropped_ids = [t.block_id for t in spec.tasks]

        conflict = self._build_conflict_attribution(
            spec,
            blocks,
            by_task,
            blocked_intervals,
            origin,
            horizon_slots,
            dropped_ids,
        )
        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        return SolverResult(
            status="INFEASIBLE",
            solve_time_ms=elapsed,
            placements=partial_placements,
            conflict=conflict,
        )

    async def solve_async(self, spec: SchedulingProblemSpec) -> SolverResult:
        return await asyncio.to_thread(self.solve, spec)

    # ------------------------------------------------------------------ #
    # LLM 形式化自修正闭环 (Self-Correction Loop)
    # ------------------------------------------------------------------ #
    async def formalize_and_solve(
        self,
        user_text: str,
        *,
        busy_slots: Optional[list[CalendarBusySlot]] = None,
        existing_tasks: Optional[list[SolverBlockSpec]] = None,
        memories: Optional[list[dict[str, Any]]] = None,
        now: Optional[datetime] = None,
        max_retries: int = 2,
        slot_energy_weights: Optional[dict[int, float]] = None,
        sleep_start_hour: int = 23,
        sleep_end_hour: int = 7,
        allow_sleep_override: bool = False,
    ) -> tuple[SchedulingProblemSpec, SolverResult, list[dict[str, Any]]]:
        """调用 LLM 生成结构化问题规格并进行领域不变量校验，失败最多重试 max_retries 次。"""
        ref_now = as_naive_datetime(now) or datetime.now().replace(second=0, microsecond=0)
        busy_list = list(busy_slots or [])
        existing_list = list(existing_tasks or [])
        mem_list = list(memories or [])
        energy_weights = dict(slot_energy_weights or {})

        mem_lines = [
            f"- [{m.get('category', 'general')}] {m.get('content', '')}"
            for m in mem_list[:8]
            if m.get("content")
        ]
        busy_lines = [
            f"- {b.start_time.isoformat(timespec='minutes')} ~ {b.end_time.isoformat(timespec='minutes')} {b.title}"
            for b in busy_list[:20]
        ]
        existing_lines = [
            f"- block_id={e.block_id}, title={e.title}, duration={e.duration_minutes}m, movable={e.movable}"
            for e in existing_list[:20]
        ]

        system_prompt = (
            "你是一个日程规划形式化编译器，负责把用户的自然语言规划需求编译为严格的 SchedulingProblemSpec JSON。\n"
            f"当前时间：{ref_now.isoformat(timespec='minutes')}。\n"
            f"默认睡眠时段：{sleep_start_hour}:00 ~ {sleep_end_hour}:00（allow_sleep_override={allow_sleep_override}）。\n"
            "约束规则：\n"
            "1. window_end 必须严格晚于 window_start；\n"
            "2. 所有任务 duration_minutes 必须 > 0；\n"
            "3. depends_on 只能引用本问题中存在的 block_id 且不得成环；\n"
            "4. 若任务有 deadline，必须晚于 earliest_start 且留足 duration_minutes；\n"
            "5. 若用户记忆中存在某个分类的耗时膨胀系数 bias_ratio，请在估算 duration_minutes 时予以体现。"
        )
        context_block = (
            f"用户请求：{user_text}\n\n"
            + ("已有固定占用的日历时段：\n" + "\n".join(busy_lines) + "\n\n" if busy_lines else "")
            + ("已有弹性任务：\n" + "\n".join(existing_lines) + "\n\n" if existing_lines else "")
            + ("相关历史画像记忆：\n" + "\n".join(mem_lines) if mem_lines else "")
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context_block},
        ]

        attempts_log: list[dict[str, Any]] = []
        last_spec: Optional[SchedulingProblemSpec] = None
        last_error: str = ""

        for attempt in range(max(0, int(max_retries)) + 1):
            try:
                candidate, metrics = await llm_client.structured_output(
                    messages, SchedulingProblemSpec
                )
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = f"结构化输出解析/Schema校验失败: {exc}"
                attempts_log.append(
                    {"attempt": attempt + 1, "valid": False, "error": last_error}
                )
                if attempt >= max_retries:
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": f"上一次生成的 JSON 未通过 Schema 校验，错误如下：\n{last_error}\n请修正后重新输出合法的 SchedulingProblemSpec。",
                    }
                )
                continue

            # 注入调用方提供的权威日历忙闲、已有任务、睡眠及精力曲线上下文
            merged_tasks = list(candidate.tasks)
            existing_ids = {t.block_id for t in merged_tasks}
            for ex in existing_list:
                if ex.block_id not in existing_ids:
                    merged_tasks.append(ex)

            candidate = candidate.model_copy(
                update={
                    "fixed_busy_slots": busy_list if busy_list else candidate.fixed_busy_slots,
                    "tasks": merged_tasks,
                    "slot_energy_weights": energy_weights
                    if energy_weights
                    else candidate.slot_energy_weights,
                    "sleep_start_hour": sleep_start_hour,
                    "sleep_end_hour": sleep_end_hour,
                    "allow_sleep_override": allow_sleep_override,
                }
            )

            domain_errors = self.validate_problem_spec(candidate, require_tasks=True)
            if domain_errors:
                last_error = "; ".join(domain_errors)
                last_spec = candidate
                attempts_log.append(
                    {
                        "attempt": attempt + 1,
                        "valid": False,
                        "error": last_error,
                        "tokens": metrics.total_tokens,
                    }
                )
                if attempt >= max_retries:
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": candidate.model_dump_json(),
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"上一次形式化结果违反领域不变量：\n{last_error}\n请修正约束后重新输出 SchedulingProblemSpec。",
                    }
                )
                continue

            attempts_log.append(
                {
                    "attempt": attempt + 1,
                    "valid": True,
                    "error": None,
                    "tokens": metrics.total_tokens,
                }
            )
            result = await self.solve_async(candidate)
            return candidate, result, attempts_log

        fallback_spec = last_spec or SchedulingProblemSpec(
            window_start=ref_now,
            window_end=ref_now + timedelta(hours=8),
            fixed_busy_slots=busy_list,
            tasks=existing_list,
            slot_energy_weights=energy_weights,
            sleep_start_hour=sleep_start_hour,
            sleep_end_hour=sleep_end_hour,
            allow_sleep_override=allow_sleep_override,
        )
        return (
            fallback_spec,
            SolverResult(
                status="ERROR",
                solve_time_ms=0.0,
                error_message=last_error or "LLM 形式化自修正达到最大重试次数",
            ),
            attempts_log,
        )


neuro_solver = NeuroSymbolicSolver()

__all__ = ["NeuroSymbolicSolver", "SLOT_MINUTES", "neuro_solver"]
