"""事件溯源（Event Sourcing）、混合检索记忆（FTS5 + Vector RRF）与反思校准器。"""
from __future__ import annotations

from datetime import datetime
import json
import logging
import math
import re
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from backend.agent.llm_client import llm_client
from backend.core.database import (
    AgentMemory,
    TaskEvent,
    TaskItem,
    as_naive_datetime,
    async_session_factory,
    datetime_to_iso,
)
from backend.core.schemas import MemoryType, TaskEventType

logger = logging.getLogger(__name__)

_ALNUM_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_MIXED_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

_COLON_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_CHINESE_HOUR_RE = re.compile(
    r"(明早|今早|早间|早上|清晨|凌晨|上午|中午|下午|傍晚|晚上|今晚|明晚|夜里)?\s*(\d{1,2})\s*[点时]"
)
_LOW_RATE_TEXT_RE = re.compile(r"(完成率|按时率|adherence).*?(\d+(?:\.\d+)?)\s*%")

_RRF_K = 60
_LOW_ADHERENCE_SCORE_THRESHOLD = 40.0


def _json_loads_safe(raw: Any, fallback: Any) -> Any:
    if raw is None:
        return fallback
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return fallback


def tokenize_for_fts(text_value: str) -> str:
    """将中英文混合文本切分为适合 SQLite FTS5 unicode61 的词元串（含中文 unigram/bigram）。"""
    src = (text_value or "").strip()
    if not src:
        return ""
    tokens: list[str] = []
    seen: set[str] = set()

    def _emit(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for match in _MIXED_TOKEN_RE.finditer(src):
        chunk = match.group(0)
        if _ALNUM_RE.fullmatch(chunk):
            _emit(chunk.lower())
        elif _CJK_RE.fullmatch(chunk):
            n = len(chunk)
            for i in range(n):
                _emit(chunk[i])
            for i in range(n - 1):
                _emit(chunk[i : i + 2])
            if n >= 3:
                _emit(chunk)

    return " ".join(tokens)


def build_fts5_match_query(query: str) -> str:
    """将用户输入安全清洗并包裹为 FTS5 MATCH 表达式，彻底杜绝操作符语法错误。"""
    src = (query or "").strip()
    if not src:
        return ""
    query_tokens: list[str] = []
    seen: set[str] = set()

    def _emit(tok: str) -> None:
        clean = tok.replace('"', "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            query_tokens.append(f'"{clean}"')

    for match in _MIXED_TOKEN_RE.finditer(src):
        chunk = match.group(0)
        if _ALNUM_RE.fullmatch(chunk):
            _emit(chunk.lower())
        elif _CJK_RE.fullmatch(chunk):
            n = len(chunk)
            if n == 1:
                _emit(chunk)
            else:
                for i in range(n - 1):
                    _emit(chunk[i : i + 2])

    return " OR ".join(query_tokens)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _memory_to_dict(
    row: AgentMemory,
    *,
    score: Optional[float] = None,
    fts_rank: Optional[int] = None,
    vector_rank: Optional[int] = None,
    vector_similarity: Optional[float] = None,
) -> dict[str, Any]:
    structured = _json_loads_safe(row.structured_json, {})
    if not isinstance(structured, dict):
        structured = {}
    data: dict[str, Any] = {
        "id": row.id,
        "sender_id": row.sender_id,
        "memory_type": row.memory_type,
        "category": row.category,
        "key": row.key,
        "content": row.content,
        "structured": structured,
        "confidence": float(row.confidence),
        "evidence_count": int(row.evidence_count),
        "decay_rate": float(row.decay_rate),
        "pinned": bool(row.pinned),
        "last_verified_at": datetime_to_iso(row.last_verified_at),
        "created_at": datetime_to_iso(row.created_at),
        "updated_at": datetime_to_iso(row.updated_at),
    }
    if score is not None:
        data["score"] = round(float(score), 6)
    if fts_rank is not None:
        data["fts_rank"] = fts_rank
    if vector_rank is not None:
        data["vector_rank"] = vector_rank
    if vector_similarity is not None:
        data["vector_similarity"] = round(float(vector_similarity), 4)
    return data


def _extract_hours_from_instruction(text_value: str) -> list[int]:
    src = text_value or ""
    hours: list[int] = []
    seen: set[int] = set()

    def _add(h: int) -> None:
        if 0 <= h <= 23 and h not in seen:
            seen.add(h)
            hours.append(h)

    for m in _COLON_TIME_RE.finditer(src):
        _add(int(m.group(1)))

    for m in _CHINESE_HOUR_RE.finditer(src):
        period = m.group(1) or ""
        h = int(m.group(2))
        if period in ("下午", "傍晚", "晚上", "今晚", "明晚", "夜里") and 1 <= h < 12:
            h += 12
        _add(h)

    return hours


class MemoryManager:
    """事件溯源、混合记忆检索、反思校准与冲突仲裁管理器。"""

    # ------------------------------------------------------------------ #
    # 1. 事件溯源 (Event Sourcing)
    # ------------------------------------------------------------------ #
    async def record_event(
        self,
        task_id: Optional[int],
        event_type: str | TaskEventType,
        *,
        category: str = "general",
        sender_id: str = "default",
        planned_minutes: Optional[int] = None,
        actual_minutes: Optional[int] = None,
        defer_minutes: int = 0,
        scheduled_hour: Optional[int] = None,
        payload: Optional[dict[str, Any]] = None,
        created_at: Optional[datetime] = None,
    ) -> TaskEvent:
        evt_val = event_type.value if isinstance(event_type, TaskEventType) else str(event_type)
        now = as_naive_datetime(created_at) or datetime.now()
        row = TaskEvent(
            task_id=int(task_id) if task_id is not None else None,
            event_type=evt_val,
            category=str(category or "general"),
            sender_id=str(sender_id or "default"),
            planned_minutes=int(planned_minutes) if planned_minutes is not None else None,
            actual_minutes=int(actual_minutes) if actual_minutes is not None else None,
            defer_minutes=max(0, int(defer_minutes or 0)),
            scheduled_hour=(
                int(scheduled_hour)
                if scheduled_hour is not None and 0 <= int(scheduled_hour) <= 23
                else None
            ),
            payload_json=json.dumps(payload or {}, ensure_ascii=False, default=str),
            created_at=now,
        )
        async with async_session_factory() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
        return row

    async def list_events(
        self,
        sender_id: Optional[str] = None,
        *,
        task_id: Optional[int] = None,
        limit: int = 200,
    ) -> list[TaskEvent]:
        stmt = select(TaskEvent)
        if sender_id is not None:
            stmt = stmt.where(TaskEvent.sender_id == str(sender_id))
        if task_id is not None:
            stmt = stmt.where(TaskEvent.task_id == int(task_id))
        stmt = stmt.order_by(TaskEvent.created_at.desc(), TaskEvent.id.desc()).limit(limit)
        async with async_session_factory() as session:
            res = await session.exec(stmt)
            return list(res.all())

    # ------------------------------------------------------------------ #
    # 2. 记忆写入与 FTS5 同步
    # ------------------------------------------------------------------ #
    async def _compute_embedding_json(self, content: str) -> str:
        try:
            vectors = await llm_client.embed_texts([content])
            if vectors and len(vectors[0]) > 0:
                return json.dumps([float(x) for x in vectors[0]])
        except Exception as exc:
            logger.debug("生成记忆向量失败，降级为纯 FTS5 模式: %s", exc)
        return "[]"

    async def add_memory(
        self,
        sender_id: str,
        memory_type: str | MemoryType,
        content: str,
        *,
        category: str = "general",
        key: str = "",
        structured: Optional[dict[str, Any]] = None,
        confidence: float = 0.75,
        decay_rate: float = 0.02,
        pinned: bool = False,
        now: Optional[datetime] = None,
    ) -> AgentMemory:
        sid = str(sender_id or "default")
        mtype = memory_type.value if isinstance(memory_type, MemoryType) else str(memory_type)
        cat = str(category or "general")
        norm_key = str(key or "").strip()
        text_content = str(content or "").strip()
        conf = max(0.0, min(1.0, float(confidence)))
        decay = max(0.0, float(decay_rate))
        struct_json = json.dumps(structured or {}, ensure_ascii=False, default=str)
        cur_dt = as_naive_datetime(now) or datetime.now()
        emb_json = await self._compute_embedding_json(text_content)

        async with async_session_factory() as session:
            row: Optional[AgentMemory] = None
            if norm_key:
                res = await session.exec(
                    select(AgentMemory)
                    .where(
                        AgentMemory.sender_id == sid,
                        AgentMemory.key == norm_key,
                    )
                    .limit(1)
                )
                row = res.first()

            if row is None:
                row = AgentMemory(
                    sender_id=sid,
                    memory_type=mtype,
                    category=cat,
                    key=norm_key,
                    content=text_content,
                    structured_json=struct_json,
                    confidence=conf,
                    evidence_count=1,
                    decay_rate=decay,
                    pinned=bool(pinned),
                    embedding_json=emb_json,
                    last_verified_at=cur_dt,
                    created_at=cur_dt,
                    updated_at=cur_dt,
                )
                session.add(row)
                await session.commit()
                await session.refresh(row)
            else:
                row.memory_type = mtype
                row.category = cat
                row.content = text_content
                row.structured_json = struct_json
                row.confidence = conf
                row.evidence_count = int(row.evidence_count or 0) + 1
                row.decay_rate = decay
                row.pinned = bool(row.pinned or pinned)
                if emb_json != "[]":
                    row.embedding_json = emb_json
                row.last_verified_at = cur_dt
                row.updated_at = cur_dt
                session.add(row)
                await session.commit()
                await session.refresh(row)

            tokenized = tokenize_for_fts(f"{row.category} {row.key} {row.content}")
            conn = await session.connection()
            await conn.execute(
                text("DELETE FROM agent_memories_fts WHERE memory_id = :mid"),
                {"mid": str(row.id)},
            )
            await conn.execute(
                text(
                    """
                    INSERT INTO agent_memories_fts (memory_id, sender_id, content, tokenized_content)
                    VALUES (:mid, :sid, :content, :tok)
                    """
                ),
                {
                    "mid": str(row.id),
                    "sid": sid,
                    "content": text_content,
                    "tok": tokenized,
                },
            )
            await session.commit()
            return row

    # ------------------------------------------------------------------ #
    # 3. 混合检索 (FTS5 BM25 + Cosine Vector + RRF + 衰减)
    # ------------------------------------------------------------------ #
    async def recall(
        self,
        sender_id: str,
        query: str,
        *,
        top_k: int = 5,
        now: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        sid = str(sender_id or "default")
        ref_now = as_naive_datetime(now) or datetime.now()
        limit_k = max(1, int(top_k))
        q_str = (query or "").strip()

        async with async_session_factory() as session:
            all_res = await session.exec(
                select(AgentMemory).where(AgentMemory.sender_id == sid)
            )
            memories = list(all_res.all())
            if not memories:
                return []

            mem_by_id: dict[int, AgentMemory] = {
                int(m.id): m for m in memories if m.id is not None
            }

            # Branch 1: FTS5 BM25
            fts_ranks: dict[int, int] = {}
            match_expr = build_fts5_match_query(q_str)
            if match_expr:
                try:
                    conn = await session.connection()
                    fts_rows = (
                        await conn.execute(
                            text(
                                """
                                SELECT memory_id, bm25(agent_memories_fts) AS bm25_score
                                FROM agent_memories_fts
                                WHERE sender_id = :sid AND agent_memories_fts MATCH :q
                                ORDER BY bm25_score ASC
                                LIMIT :lim
                                """
                            ),
                            {"sid": sid, "q": match_expr, "lim": max(limit_k * 5, 25)},
                        )
                    ).fetchall()
                    for idx, r in enumerate(fts_rows, start=1):
                        try:
                            mid = int(r[0])
                        except (TypeError, ValueError):
                            continue
                        if mid in mem_by_id and mid not in fts_ranks:
                            fts_ranks[mid] = idx
                except OperationalError as exc:
                    logger.warning("FTS5 检索遇到语法异常，已降级为 LIKE 检索: %s", exc)

            # Branch 2: LIKE 兜底（当无有效词元或 FTS5 未命中时）
            like_ranks: dict[int, int] = {}
            if not fts_ranks and q_str:
                q_lower = q_str.lower()
                matched_like = [
                    m
                    for m in memories
                    if q_lower in (m.content or "").lower()
                    or q_lower in (m.key or "").lower()
                    or q_lower in (m.category or "").lower()
                ]
                matched_like.sort(
                    key=lambda m: (bool(m.pinned), float(m.confidence), m.updated_at),
                    reverse=True,
                )
                for idx, m in enumerate(matched_like[: max(limit_k * 3, 15)], start=1):
                    if m.id is not None:
                        like_ranks[int(m.id)] = idx

        # Branch 3: Cosine 向量检索（若 Embedding API 已配置）
        vector_ranks: dict[int, int] = {}
        vector_sims: dict[int, float] = {}
        if q_str:
            try:
                q_vecs = await llm_client.embed_texts([q_str])
            except Exception:
                q_vecs = []
            if q_vecs and len(q_vecs[0]) > 0:
                q_vec = [float(x) for x in q_vecs[0]]
                scored_vecs: list[tuple[float, int]] = []
                for mid, m in mem_by_id.items():
                    emb = _json_loads_safe(m.embedding_json, [])
                    if isinstance(emb, list) and len(emb) == len(q_vec) and len(emb) > 0:
                        sim = _cosine_similarity(q_vec, [float(x) for x in emb])
                        vector_sims[mid] = sim
                        scored_vecs.append((sim, mid))
                scored_vecs.sort(key=lambda item: item[0], reverse=True)
                for idx, (sim, mid) in enumerate(scored_vecs, start=1):
                    if sim > 0.0:
                        vector_ranks[mid] = idx

        # 确定候选集合；若空查询则全量按置信度与时效排序
        if q_str:
            candidate_ids = set(fts_ranks.keys()) | set(vector_ranks.keys()) | set(like_ranks.keys())
            if not candidate_ids:
                return []
        else:
            candidate_ids = set(mem_by_id.keys())

        results: list[tuple[float, dict[str, Any]]] = []
        for mid in candidate_ids:
            m = mem_by_id[mid]
            r_fts = fts_ranks.get(mid)
            r_vec = vector_ranks.get(mid)
            r_like = like_ranks.get(mid)

            if r_fts is not None or r_vec is not None:
                rrf = (1.0 / (_RRF_K + r_fts) if r_fts is not None else 0.0) + (
                    1.0 / (_RRF_K + r_vec) if r_vec is not None else 0.0
                )
            elif r_like is not None:
                rrf = 1.0 / (_RRF_K + r_like)
            else:
                rrf = 1.0 / (_RRF_K + 1)

            age_days = max(0.0, (ref_now - m.last_verified_at).total_seconds() / 86400.0)
            if m.pinned:
                decay_factor = max(1.0, float(m.confidence))
            else:
                decay_factor = max(
                    0.2, float(m.confidence) * math.exp(-float(m.decay_rate) * age_days)
                )
            final_score = rrf * decay_factor
            results.append(
                (
                    final_score,
                    _memory_to_dict(
                        m,
                        score=final_score,
                        fts_rank=r_fts,
                        vector_rank=r_vec,
                        vector_similarity=vector_sims.get(mid),
                    ),
                )
            )

        results.sort(key=lambda item: (item[0], item[1]["pinned"], item[1]["confidence"]), reverse=True)
        return [item[1] for item in results[:limit_k]]

    # ------------------------------------------------------------------ #
    # 4. 反思巩固器 (Reflection Consolidator) & 拖延破冰检测
    # ------------------------------------------------------------------ #
    async def detect_procrastination(
        self,
        sender_id: str = "default",
        task_id: Optional[int] = None,
        *,
        now: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        sid = str(sender_id or "default")
        ref_now = as_naive_datetime(now) or datetime.now()

        async with async_session_factory() as session:
            stmt = select(TaskEvent).where(
                TaskEvent.sender_id == sid,
                TaskEvent.task_id.is_not(None),
            )
            if task_id is not None:
                stmt = stmt.where(TaskEvent.task_id == int(task_id))
            stmt = stmt.order_by(TaskEvent.created_at.asc(), TaskEvent.id.asc())
            events = list((await session.exec(stmt)).all())

            if not events:
                return []

            task_ids = sorted({int(e.task_id) for e in events if e.task_id is not None})
            tasks_map: dict[int, TaskItem] = {}
            if task_ids:
                t_res = await session.exec(
                    select(TaskItem).where(TaskItem.id.in_(task_ids))  # type: ignore[attr-defined]
                )
                for t in t_res.all():
                    if t.id is not None:
                        tasks_map[int(t.id)] = t

        grouped: dict[int, list[TaskEvent]] = {}
        for ev in events:
            if ev.task_id is not None:
                grouped.setdefault(int(ev.task_id), []).append(ev)

        alerts: list[dict[str, Any]] = []
        terminal_types = {
            TaskEventType.COMPLETED.value,
            TaskEventType.OVERDUE_COMPLETED.value,
            TaskEventType.CANCELLED.value,
        }

        for tid, ev_list in grouped.items():
            task_obj = tasks_map.get(tid)
            if task_obj is not None and task_obj.status in ("completed", "cancelled"):
                continue
            if ev_list and ev_list[-1].event_type in terminal_types:
                continue

            # 统计最近尾部连续 deferred 次数
            consecutive_deferrals = 0
            total_deferrals = 0
            for ev in ev_list:
                if ev.event_type == TaskEventType.DEFERRED.value:
                    total_deferrals += 1
            for ev in reversed(ev_list):
                if ev.event_type == TaskEventType.DEFERRED.value:
                    consecutive_deferrals += 1
                elif ev.event_type == TaskEventType.RESCHEDULED.value:
                    continue
                else:
                    break

            title = task_obj.title if task_obj is not None else f"任务 #{tid}"
            critical_stall = False
            if task_obj is not None and task_obj.deadline is not None:
                dl = as_naive_datetime(task_obj.deadline)
                if dl is not None:
                    hours_left = (dl - ref_now).total_seconds() / 3600.0
                    if 0.0 <= hours_left <= 6.0 and total_deferrals >= 2:
                        critical_stall = True

            if consecutive_deferrals >= 3 or critical_stall:
                reason = (
                    f"连续推迟 {consecutive_deferrals} 次"
                    if consecutive_deferrals >= 3
                    else f"临近截止不足 6 小时且已推迟 {total_deferrals} 次"
                )
                alerts.append(
                    {
                        "task_id": tid,
                        "title": title,
                        "consecutive_deferrals": consecutive_deferrals,
                        "total_deferrals": total_deferrals,
                        "critical_stall": critical_stall,
                        "reason": reason,
                        "micro_step_minutes": 15,
                        "suggestion": (
                            f"检测到任务「{title}」{reason}，可能存在启动阻力。"
                            "建议立即插入一个 15 分钟破冰微步骤：仅完成打开材料并写出核心提纲/前3行，降低启动门槛。"
                        ),
                    }
                )

        return alerts

    async def run_reflection(
        self,
        sender_id: str = "default",
        *,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        sid = str(sender_id or "default")
        ref_now = as_naive_datetime(now) or datetime.now()

        async with async_session_factory() as session:
            res = await session.exec(
                select(TaskEvent)
                .where(TaskEvent.sender_id == sid)
                .order_by(TaskEvent.created_at.asc(), TaskEvent.id.asc())
            )
            events = list(res.all())

        # 1. 按任务类别计算耗时膨胀系数 (bias_ratio:{cat})
        cat_ratios: dict[str, list[float]] = {}
        for ev in events:
            cat = ev.category or "general"
            if (
                ev.planned_minutes is not None
                and ev.planned_minutes > 0
                and ev.actual_minutes is not None
                and ev.actual_minutes > 0
            ):
                ratio = float(ev.actual_minutes) / float(ev.planned_minutes)
                cat_ratios.setdefault(cat, []).append(ratio)

        bias_ratios: dict[str, float] = {}
        for cat, ratios in cat_ratios.items():
            avg_ratio = sum(ratios) / len(ratios)
            avg_ratio = round(max(0.5, min(5.0, avg_ratio)), 2)
            bias_ratios[cat] = avg_ratio
            await self.add_memory(
                sid,
                MemoryType.SEMANTIC,
                f"分类「{cat}」任务历史实际耗时与预估比值为 {avg_ratio:.2f}x（基于 {len(ratios)} 条样本），规划时应按 {avg_ratio:.2f} 倍预留时间。",
                category=cat,
                key=f"bias_ratio:{cat}",
                structured={
                    "category": cat,
                    "bias_ratio": avg_ratio,
                    "sample_count": len(ratios),
                },
                confidence=min(0.95, 0.65 + 0.05 * len(ratios)),
                now=ref_now,
            )

        # 2. 按小时计算时段履约率热力图 (slot_heatmap)
        hour_counts: dict[int, dict[str, int]] = {}
        for ev in events:
            if ev.scheduled_hour is None or not (0 <= ev.scheduled_hour <= 23):
                continue
            h = int(ev.scheduled_hour)
            bucket = hour_counts.setdefault(h, {"on_time": 0, "miss": 0})
            if ev.event_type == TaskEventType.COMPLETED.value:
                bucket["on_time"] += 1
            elif ev.event_type in (
                TaskEventType.DEFERRED.value,
                TaskEventType.OVERDUE_COMPLETED.value,
            ):
                bucket["miss"] += 1

        hour_scores: dict[int, float] = {}
        for h, counts in sorted(hour_counts.items()):
            total = counts["on_time"] + counts["miss"]
            if total > 0:
                score = round((counts["on_time"] / total) * 100.0, 1)
                hour_scores[h] = score

        if hour_scores:
            low_hours = [f"{h:02d}:00({s:.0f}%)" for h, s in hour_scores.items() if s < 40.0]
            high_hours = [f"{h:02d}:00({s:.0f}%)" for h, s in hour_scores.items() if s >= 70.0]
            summary_parts: list[str] = ["用户分时段履约热力图已更新。"]
            if high_hours:
                summary_parts.append("高效时段：" + "、".join(high_hours) + "。")
            if low_hours:
                summary_parts.append("按时完成率较低时段：" + "、".join(low_hours) + "。")
            await self.add_memory(
                sid,
                MemoryType.SEMANTIC,
                "".join(summary_parts),
                category="schedule_habit",
                key="slot_heatmap",
                structured={
                    "hour_scores": {str(k): v for k, v in hour_scores.items()},
                    "hour_stats": {str(k): v for k, v in hour_counts.items()},
                },
                confidence=0.85,
                now=ref_now,
            )

        # 3. 拖延检测
        procrastination_alerts = await self.detect_procrastination(sid, now=ref_now)

        return {
            "sender_id": sid,
            "events_processed": len(events),
            "bias_ratios": bias_ratios,
            "slot_heatmap": hour_scores,
            "procrastination_alerts": procrastination_alerts,
        }

    # ------------------------------------------------------------------ #
    # 5. 短期明确指令 vs 长期历史记忆 冲突仲裁
    # ------------------------------------------------------------------ #
    def arbitrate_conflict(
        self,
        explicit_instruction: str,
        recalled_memories: list[dict[str, Any]],
        *,
        target_hours: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        resolved_hours = (
            [int(h) for h in target_hours if 0 <= int(h) <= 23]
            if target_hours is not None
            else _extract_hours_from_instruction(explicit_instruction)
        )

        conflicting: list[dict[str, Any]] = []
        flagged_hours: set[int] = set()

        for mem in recalled_memories or []:
            key = str(mem.get("key") or "")
            content = str(mem.get("content") or "")
            structured = mem.get("structured")
            if not isinstance(structured, dict):
                structured = _json_loads_safe(mem.get("structured_json"), {})
                if not isinstance(structured, dict):
                    structured = {}

            is_conflict = False
            # Case A: slot_heatmap 结构化评分 < 40
            hour_scores = structured.get("hour_scores")
            if isinstance(hour_scores, dict) and resolved_hours:
                for h in resolved_hours:
                    val = hour_scores.get(h)
                    if val is None:
                        val = hour_scores.get(str(h))
                    if val is not None:
                        try:
                            if float(val) < _LOW_ADHERENCE_SCORE_THRESHOLD:
                                is_conflict = True
                                flagged_hours.add(h)
                        except (TypeError, ValueError):
                            pass

            # Case B: 语义文本描述了某时段低完成率（例如“早上9点前完成率仅10%”）
            if not is_conflict and resolved_hours:
                mem_hours = _extract_hours_from_instruction(content)
                low_match = _LOW_RATE_TEXT_RE.search(content)
                has_negative_cue = (
                    (low_match is not None and float(low_match.group(2)) < 40.0)
                    or ("较低" in content)
                    or ("拖延" in content)
                    or ("不建议" in content)
                )
                if has_negative_cue:
                    for h in resolved_hours:
                        if h in mem_hours:
                            is_conflict = True
                            flagged_hours.add(h)
                        elif "9点前" in content and h < 9:
                            is_conflict = True
                            flagged_hours.add(h)
                        elif ("早" in content or "早上" in content) and 5 <= h <= 9:
                            is_conflict = True
                            flagged_hours.add(h)

            if is_conflict or (key == "slot_heatmap" and flagged_hours):
                conflicting.append(
                    {
                        "id": mem.get("id"),
                        "key": key,
                        "content": content,
                    }
                )

        if conflicting:
            sorted_h = sorted(flagged_hours or set(resolved_hours))
            if sorted_h:
                start_h = min(sorted_h)
                end_h = max(sorted_h) + 1
                hour_desc = f"{start_h:02d}:00–{end_h:02d}:00"
            else:
                hour_desc = "该"
            return {
                "override_applied": True,
                "allow_override": True,
                "target_hours": resolved_hours,
                "warning": (
                    f"⚠️ 历史记录显示您在 {hour_desc} 时段按时完成率较低，"
                    "已按您本次明确要求排入，并在完成后重新校准。"
                ),
                "conflicting_memories": conflicting,
            }

        return {
            "override_applied": False,
            "allow_override": True,
            "target_hours": resolved_hours,
            "warning": None,
            "conflicting_memories": [],
        }

    # ------------------------------------------------------------------ #
    # 6. Web UI Memory 画像 CRUD
    # ------------------------------------------------------------------ #
    async def list_memories(
        self,
        sender_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if q and q.strip() and sender_id:
            return await self.recall(sender_id, q.strip(), top_k=limit)

        stmt = select(AgentMemory)
        if sender_id is not None:
            stmt = stmt.where(AgentMemory.sender_id == str(sender_id))
        if memory_type:
            stmt = stmt.where(AgentMemory.memory_type == str(memory_type))
        stmt = stmt.order_by(
            AgentMemory.pinned.desc(),
            AgentMemory.updated_at.desc(),
            AgentMemory.id.desc(),
        ).limit(limit)

        async with async_session_factory() as session:
            rows = list((await session.exec(stmt)).all())

        if q and q.strip():
            q_lower = q.strip().lower()
            rows = [
                r
                for r in rows
                if q_lower in (r.content or "").lower()
                or q_lower in (r.key or "").lower()
                or q_lower in (r.category or "").lower()
            ]
        return [_memory_to_dict(r) for r in rows]

    async def delete_memory(self, memory_id: int) -> bool:
        try:
            mid = int(memory_id)
        except (TypeError, ValueError):
            return False

        async with async_session_factory() as session:
            row = await session.get(AgentMemory, mid)
            if row is None:
                return False
            conn = await session.connection()
            await conn.execute(
                text("DELETE FROM agent_memories_fts WHERE memory_id = :mid"),
                {"mid": str(mid)},
            )
            await session.delete(row)
            await session.commit()
            return True

    async def toggle_pin(
        self, memory_id: int, pinned: Optional[bool] = None
    ) -> Optional[dict[str, Any]]:
        try:
            mid = int(memory_id)
        except (TypeError, ValueError):
            return None

        async with async_session_factory() as session:
            row = await session.get(AgentMemory, mid)
            if row is None:
                return None
            row.pinned = (not row.pinned) if pinned is None else bool(pinned)
            row.updated_at = datetime.now()
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return _memory_to_dict(row)


memory_manager = MemoryManager()

__all__ = [
    "MemoryManager",
    "build_fts5_match_query",
    "memory_manager",
    "tokenize_for_fts",
]
