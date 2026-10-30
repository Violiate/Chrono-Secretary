"""Three-stage intent parsing; simple commands never require a model request."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backend.core.config_manager import config_manager
from backend.core.schemas import IntentType, NLUResult
from backend.core.temporal import (
    parse_datetime as _parse_cn_datetime, TEMPORAL_PATTERN as _DT_PART_PATTERN,
    normalize, number as _number, DATE,
)

logger = logging.getLogger(__name__)
_NUMBER = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+(?:个半)?|半)"
_DURATION = rf"(?P<number>{_NUMBER})\s*(?:个)?\s*(?P<unit>分钟|分|小时|钟头|天)"

_DDL_HINT_RE = re.compile(
    r"截止|最晚|最迟|DDL|作答|提交|上交|交作业|前完成|前交|题量|满分|测验|测试|练习|作业|实验|报告|论文|问卷|报名|申报|打卡",
    re.I,
)
_NOISE_KV_RE = re.compile(
    r"(?:题量|满分|总分|得分|分值|状态|完成状态|发布人|创建人|限时|允许尝试)\s*[:：]\s*[^\s，,；;\n]+",
    re.I,
)


def _sync_post_chat_completions(endpoint: str, api_key: str, payload: dict, timeout_sec: float) -> tuple[int, str]:
    """Use standard library urllib.request to avoid third-party httpx/httpx2 wrapper conflicts."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "User-Agent": "ChronoSecretary/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            text = resp.read().decode("utf-8", errors="replace")
            return int(status), text
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = str(exc)
        return int(exc.code), err_body


def _duration_to_minutes(num_str: str, unit: str) -> int:
    num_clean = num_str.strip()
    if num_clean in ("半", "半个") and unit in ("小时", "钟头", "天"):
        value = 0.5 * (60 if unit in ("小时", "钟头") else 1440)
    else:
        value = _number(num_clean) * {"分钟": 1, "分": 1, "小时": 60, "钟头": 60, "天": 1440}[unit]
    if not value.is_integer() or not 0 < value <= 5256000:
        raise ValueError("Duration must be a positive whole number of minutes")
    return int(value)


def _minutes(match: re.Match) -> int:
    return _duration_to_minutes(match.group("number"), match.group("unit"))


_TIME_RANGE_RE = re.compile(
    rf"(?P<label>(?:作答|提交|截止|开放|有效|考试|活动|会议|开始|结束|持续|起止)?(?:时间|日期|期限)\s*[:：]\s*)?"
    rf"(?P<start>{_DT_PART_PATTERN})\s*(?:至|到|~|～|—|–|--|\s-\s|to)\s*(?P<end>{_DT_PART_PATTERN})",
    re.I,
)


def _parse_quote_reply_time(text: str, now: datetime, reference: datetime | None = None) -> datetime | None:
    """通用引用回复时间提取：支持 '截止时间是11-07 11:52'、'改到明天下午3点'、'11-07 11:52截止'、纯时间等。"""
    cleaned = text.strip(" ，。！？!?；;\t\r\n")
    # 去除常见口语前缀与后缀
    stripped = re.sub(
        r"^(?:请|帮我|麻烦)?(?:把|将)?(?:这个|该|此)?(?:任务|事项|日程|备忘|作业|DDL)?(?:的)?"
        r"(?:截止时间|开始时间|提醒时间|结束时间|时间|日期|DDL|截止)?"
        r"\s*(?:是|为|设为|设置为|定在|定为|改到|改为|改成|调整到|调整为|推到|推迟到|延后到|换到|更新为|变成|[:：])?\s*",
        "",
        cleaned,
        flags=re.I,
    )
    stripped = re.sub(
        r"\s*(?:前|之前)?(?:截止|完成|交|提交)?(?:吧|呀|呢|哦|哈|再提醒(?:我)?)?$",
        "",
        stripped,
        flags=re.I,
    ).strip(" ，。！？!?：:")
    dt = _parse_cn_datetime(stripped, now, reference=reference)
    if dt is not None:
        return dt

    return None


def _parse_notice_or_time_range(text: str, now: datetime) -> NLUResult | None:
    """
    通用多行通知/作业卡片与时间区间解析器：
    - 自动识别 '<start> 至/到/~/- <end>' 时间范围（如 '课堂练习第五章\\n题量: 1 满分: 100 作答时间:10-27 11:52至11-07 11:52'）
    - 自动区分『长跨度/作业作答窗口 -> DDL (取结束时间 deadline)』与『短时会议/活动 -> 日程 (取 start_time + end_time)』
    - 自动清洗题量/满分等元信息噪音，提取干净标题并保留详情到 description
    """
    body_text, adv_mins = _extract_advance_minutes(text)
    m_range = _TIME_RANGE_RE.search(body_text)
    if not m_range:
        return None

    start_dt = _parse_cn_datetime(m_range.group("start"), now)
    if start_dt is None:
        return None
    end_dt = _parse_cn_datetime(m_range.group("end"), now, default_date=start_dt)
    if end_dt is None:
        return None
    if end_dt <= start_dt:
        if end_dt.date() == start_dt.date() and start_dt.hour >= 12 and 1 <= end_dt.hour <= 11:
            end_dt += timedelta(hours=12)
        elif end_dt.date() < start_dt.date() and (start_dt.date() - end_dt.date()).days > 60:
            try:
                end_dt = end_dt.replace(year=end_dt.year + 1)
            except ValueError:
                pass
    if end_dt <= start_dt:
        return None

    # 提取元数据（如 "题量: 1", "满分: 100"）放入 description
    noise_items = [m.group(0).strip() for m in _NOISE_KV_RE.finditer(body_text)]

    # 从文本中移除时间区间及元数据，提取干净的事项标题
    without_range = (body_text[: m_range.start()] + " " + body_text[m_range.end() :]).strip()
    without_noise = _NOISE_KV_RE.sub(" ", without_range)
    lines = [
        re.sub(r"\s+", " ", ln).strip(" ，,。！？!?；;：:-—")
        for ln in without_noise.splitlines()
    ]
    lines = [ln for ln in lines if ln]
    if not lines:
        return None

    title = re.sub(r"^(?:提醒我|请提醒我)\s*", "", lines[0]).strip(" ，,。：:")
    if not title:
        return None

    extra_desc_parts = lines[1:] + noise_items
    label_str = (m_range.group("label") or "").strip(" ：:")
    range_summary = f"{label_str + ': ' if label_str else ''}{m_range.group('start').strip()} 至 {m_range.group('end').strip()}"
    if range_summary not in extra_desc_parts:
        extra_desc_parts.append(range_summary)
    description = " | ".join(extra_desc_parts) if extra_desc_parts else None

    duration = end_dt - start_dt
    is_ddl_window = (
        bool(_DDL_HINT_RE.search(body_text))
        or duration >= timedelta(hours=12)
        or (start_dt <= now < end_dt)
    )

    if is_ddl_window:
        return NLUResult(
            intent=IntentType.CREATE_MEMO_DDL,
            title=title,
            description=description,
            deadline=end_dt,
            remind_advance_minutes=adv_mins,
        )
    return NLUResult(
        intent=IntentType.CREATE_SCHEDULE,
        title=title,
        description=description,
        start_time=start_dt,
        end_time=end_dt,
        remind_advance_minutes=adv_mins,
    )


def _extract_rrule_and_clean_title(title: str) -> tuple[str, str | None]:
    """从标题末尾提取常见重复规则（如'，并且重复提醒'、'每天重复'、'每周重复'）。"""
    rrule = None
    cleaned = title.strip(" ，。！？!?")
    patterns = [
        (r"[，,\s]*(?:并且|并)?(?:每天|每日)(?:都)?(?:重复)?(?:提醒)?$", "FREQ=DAILY"),
        (r"[，,\s]*(?:并且|并)?每周(?:都)?(?:重复)?(?:提醒)?$", "FREQ=WEEKLY"),
        (r"[，,\s]*(?:并且|并)?每月(?:都)?(?:重复)?(?:提醒)?$", "FREQ=MONTHLY"),
        (r"[，,\s]*(?:并且|并)?(?:每个)?工作日(?:都)?(?:重复)?(?:提醒)?$", "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"),
        (r"[，,\s]*(?:并且|并)?重复提醒(?:我)?$", "FREQ=DAILY"),
    ]
    for pat, rule in patterns:
        if re.search(pat, cleaned):
            rrule = rule
            cleaned = re.sub(pat, "", cleaned).strip(" ，。！？!?")
            break
    return cleaned, rrule


def _extract_advance_minutes(text: str) -> tuple[str, list[int] | None]:
    """提取末尾如 '，提前1天提醒我' / '，提前半天提醒'。"""
    cleaned = text.strip(" ，。！？!?")
    m = re.search(
        rf"[，,\s]*提前\s*(?P<num>{_NUMBER}|半)\s*(?:个)?(?P<unit>分钟|分|小时|钟头|天)(?:提醒(?:我)?)?$",
        cleaned,
    )
    if not m:
        return cleaned, None
    try:
        mins = _duration_to_minutes(m.group("num"), m.group("unit"))
        cleaned = cleaned[: m.start()].strip(" ，。！？!?")
        return cleaned, [mins]
    except ValueError:
        return cleaned, None


_TEMPORAL_SLOT_RE = re.compile(rf"{_DT_PART_PATTERN}|{_DURATION}\s*(?:之)?后")


def _parse_single_creation(text: str, now: datetime) -> NLUResult | None:
    """Extract slots independently of word order; only accept one complete time.

    Complex notices/ranges and recurrence are separate intents, not accidental
    titles left behind by a partially matched sentence.
    """
    body, advances = _extract_advance_minutes(text)
    body, rrule = _extract_rrule_and_clean_title(body)
    if re.search(r"每天|每日|每周|每月|工作日|不要|不是|或者|还是", body):
        return None
    matches = list(_TEMPORAL_SLOT_RE.finditer(body))
    if len(matches) != 1:
        return None
    match = matches[0]
    when = _parse_cn_datetime(match.group(), now)
    if when is None:
        return NLUResult(clarification="日期或时刻无效，请检查月份、日期及小时分钟后重发。")
    title = (body[:match.start()] + " " + body[match.end():]).strip()
    if re.search(r"改到|改成|改为|推迟|延后|调整到", title):
        return NLUResult(clarification="请引用要修改的任务，或使用‘#编号 改到具体时间’。")
    is_ddl = bool(re.search(r"截止|最晚|最迟|DDL|前完成|前交", body, re.I))
    # Strip instruction words at the slot boundaries, not arbitrary title text.
    title = re.sub(r"(?:截止(?:时间|日期)?|最晚提交时间|提交截止|DDL)\s*[:：是为]?", " ", title, flags=re.I)
    title = re.sub(r"(?:请)?提醒我", " ", title)
    title = re.sub(r"^(?:请|在|于)\s*", "", title.strip())
    title = re.sub(r"(?:(?:最晚|最迟|要在|在|于)\s*)+$", "", title.strip())
    title = re.sub(r"^(?:之前|前)\s*(?:把|将)?", "", title.strip())
    title = re.sub(r"(?:之前|前)?(?:截止)?[吧呀]?$", "", title.strip())
    title = re.sub(r"\s+", " ", title).strip(" ，,。:：;；")
    if not title:
        return NLUResult(clarification="时间已识别，请补充需要提醒的事项名称。")
    if not is_ddl and re.fullmatch(DATE, match.group().strip()) and not match.group().endswith("后"):
        return NLUResult(clarification="请补充具体几点提醒；如果是截止日期，请说明‘截止’。")
    return NLUResult(
        intent=IntentType.CREATE_MEMO_DDL if is_ddl else IntentType.CREATE_SCHEDULE,
        title=title, deadline=when if is_ddl else None,
        start_time=None if is_ddl else when,
        remind_advance_minutes=advances, rrule_str=rrule,
    )


class NLUEngine:
    def _now(self) -> datetime:
        return datetime.now(ZoneInfo(config_manager.get("timezone", "Asia/Shanghai")))

    async def parse(self, text: str, has_reply: bool = False, reference_time: datetime | None = None) -> NLUResult:
        text = normalize(text)
        if not text:
            return NLUResult(intent=IntentType.UNKNOWN)
        now = self._now()
        compact = re.sub(r"[\s，。！!？?]", "", text)
        if has_reply:
            if re.fullmatch(r"(?:已完成|完成了?|搞定了?|做好了?|已做|做完了?|1)", compact):
                return NLUResult(intent=IntentType.COMPLETE_TASK)
            if re.fullmatch(r"(?:取消了?|删除|算了|不做了|不用了|2)", compact):
                return NLUResult(intent=IntentType.CANCEL_TASK)
            match = re.fullmatch(rf"(?:推迟|延后|晚点|推后|晚|过)(?:了)?\s*{_DURATION}(?:吧|后)?(?:再提醒(?:我)?)?", compact)
            if match:
                try:
                    return NLUResult(intent=IntentType.MODIFY_TASK, snooze_minutes=_minutes(match))
                except ValueError:
                    return NLUResult(intent=IntentType.UNKNOWN)
            reply_dt = _parse_quote_reply_time(text, now, reference_time)
            if reply_dt is not None:
                return NLUResult(intent=IntentType.MODIFY_TASK, start_time=reply_dt, deadline=reply_dt)
            slots = list(_TEMPORAL_SLOT_RE.finditer(text))
            if len(slots) > 1:
                return NLUResult(clarification="识别到多个时间，请明确这项任务要改到哪一个日期和时刻。")
            if slots and _parse_cn_datetime(slots[0].group(), now, reference=reference_time) is None:
                return NLUResult(clarification="日期或时刻无效，请检查月份、日期及小时分钟后重发。")
            reminder_body, advances = _extract_advance_minutes(text)
            if advances is not None and not reminder_body:
                return NLUResult(intent=IntentType.MODIFY_TASK, remind_advance_minutes=advances)
        elif re.fullmatch(r"(?:我?还有什么(?:事|事情|任务|作业)?没做(?:完)?(?:的)?|未完成(?:事项|列表)?|待办列表|查(?:看)?(?:日程|待办)|(?:最近)?有什么DDL|查看待办)", compact, re.I):
            return NLUResult(intent=IntentType.QUERY_PENDING)

        if not has_reply:
            # L1-0: 免引用跨端操作（按 #ID 或 事项名称 推迟/改期/完成/取消，0 Token）
            m_id_done = re.fullmatch(r"(?:把)?\s*#?(?P<tid>\d+)\s*(?:号任务)?\s*(?:已完成|完成了?|搞定了?|做好了?|已做|做完了?)", compact) or re.fullmatch(
                r"(?:已完成|完成了?|搞定了?)\s*#?(?P<tid>\d+)", compact
            )
            if m_id_done:
                return NLUResult(intent=IntentType.COMPLETE_TASK, title=f"#{m_id_done.group('tid')}")

            m_id_cancel = re.fullmatch(r"(?:把)?\s*#?(?P<tid>\d+)\s*(?:号任务)?\s*(?:取消了?|删除|算了|不做了)", compact) or re.fullmatch(
                r"(?:取消|删除)\s*#?(?P<tid>\d+)", compact
            )
            if m_id_cancel:
                return NLUResult(intent=IntentType.CANCEL_TASK, title=f"#{m_id_cancel.group('tid')}")

            m_named_snooze = re.fullmatch(
                rf"(?:把|将)?\s*(?P<target>#\d+|.+?)\s*(?:推迟|延后|推后)\s*{_DURATION}(?:吧|后)?(?:再提醒(?:我)?)?",
                text.strip(" ，。！？!?"),
            )
            if m_named_snooze:
                try:
                    t_name = m_named_snooze.group("target").strip()
                    if t_name:
                        return NLUResult(intent=IntentType.MODIFY_TASK, title=t_name, snooze_minutes=_minutes(m_named_snooze))
                except ValueError:
                    pass

            m_named_resched = re.match(
                r"^(?:把|将)?\s*(?P<target>#\d+|.+?)\s*(?:的)?(?:截止时间|开始时间|提醒时间|时间)?(?:改到|改为|改成|调整到|调整为|推到|推迟到|延后到|换到)\s*(?P<time_expr>.+?)(?:吧|再提醒(?:我)?)?$",
                text.strip(" ，。！？!?"),
            )
            if m_named_resched:
                dt = _parse_cn_datetime(m_named_resched.group("time_expr"), now)
                t_name = m_named_resched.group("target").strip()
                if dt is not None and t_name:
                    return NLUResult(intent=IntentType.MODIFY_TASK, title=t_name,
                                     time_expression=m_named_resched.group("time_expr"),
                                     start_time=dt, deadline=dt)
                return NLUResult(clarification="未能确定新的时间，请检查日期和时刻，或引用任务后说明修改内容。")

            m_named_done = re.fullmatch(r"(?:把|将)?\s*(?P<target>.+?)\s*(?:设为|标记为)?(?:已完成|做完了|搞定了|做好了)", text.strip(" ，。！？!?"))
            if m_named_done and len(m_named_done.group("target").strip()) >= 2:
                return NLUResult(intent=IntentType.COMPLETE_TASK, title=m_named_done.group("target").strip())

            m_named_cancel = re.fullmatch(r"(?:取消|删除)(?:任务|日程|备忘)?\s*(?P<target>#\d+|.+)", text.strip(" ，。！？!?"))
            if m_named_cancel and len(m_named_cancel.group("target").strip()) >= 2:
                return NLUResult(intent=IntentType.CANCEL_TASK, title=m_named_cancel.group("target").strip())

            # L1-Range: 通用时间区间与多行通知卡片解析（如学习通/雨课堂复制的 "作答时间:10-27 11:52至11-07 11:52"）
            range_res = _parse_notice_or_time_range(text, now)
            if range_res is not None:
                return range_res

            result = _parse_single_creation(text, now)
            if result is not None:
                return result

        result = await self._parse_llm(text, has_reply, now=now, reference_time=reference_time)
        if result.intent == IntentType.UNKNOWN and not result.clarification:
            result.clarification = "未能确定这句话的操作和时间，请说明具体日期、时刻及事项；修改已有事项请引用对应任务。"
        return result

    async def parse_message(self, text: str, has_reply: bool = False) -> NLUResult:
        return await self.parse(text, has_reply=has_reply)

    def _normalize_llm_result(self, result: NLUResult, text: str, has_reply: bool, now: datetime) -> NLUResult:
        """对 LLM 返回结果执行通用后处理兜底，防止时间区间误取开始时间、单时间点误填相同 end_time 或引用回复误判为新建。"""
        if has_reply:
            # 引用已有任务时，只要提取到了任何时间或提醒变更，统一归并为 modify_task
            target_dt = result.deadline or result.end_time or result.start_time
            if result.intent in (IntentType.CREATE_SCHEDULE, IntentType.CREATE_MEMO_DDL, IntentType.UNKNOWN):
                if target_dt or result.snooze_minutes or result.remind_advance_minutes or result.rrule_str:
                    result.intent = IntentType.MODIFY_TASK
                    if not re.search(r"标题|改名|叫做|改为", text):
                        result.title = None
            if result.intent == IntentType.MODIFY_TASK and target_dt:
                result.start_time = target_dt
                result.deadline = target_dt
                result.end_time = None
            return result

        # 非引用场景：
        # 1. 若 LLM 同时给出了 start_time 和 end_time
        if result.start_time and result.end_time:
            if result.end_time <= result.start_time:
                # 单时间点日程被 LLM 重复填入了相同的 start_time 和 end_time，直接清空冗余的 end_time
                result.end_time = None
            else:
                span = result.end_time - result.start_time
                if _DDL_HINT_RE.search(text) or span >= timedelta(hours=12) or (result.start_time <= now < result.end_time):
                    result.intent = IntentType.CREATE_MEMO_DDL
                    result.deadline = result.end_time
                    result.start_time = None
                    result.end_time = None

        # 2. 对齐各意图的标准时间槽位
        if result.intent == IntentType.CREATE_MEMO_DDL:
            result.deadline = result.deadline or result.end_time or result.start_time
            result.start_time = None
            result.end_time = None
        elif result.intent == IntentType.CREATE_SCHEDULE:
            if not result.start_time:
                result.start_time = result.deadline or result.end_time
                result.end_time = None
            result.deadline = None
        return result

    async def _parse_llm(self, text: str, has_reply: bool, *, now: datetime | None = None, reference_time: datetime | None = None) -> NLUResult:
        key = config_manager.get("llm_api_key", "")
        if not key:
            return NLUResult(intent=IntentType.UNKNOWN)
        now = now or self._now()
        prompt = (
            "你是中文日程与备忘录秘书的意图与槽位提取器。"
            f"当前精确本地时间为 {now.isoformat(timespec='seconds')}，"
            f"星期{['一','二','三','四','五','六','日'][now.weekday()]}，时区 {now.tzinfo}。"
            f"当前消息是否引用了已有任务（has_reply）：{has_reply}。\n"
            "请只输出一个严格的 JSON 对象（不要使用 ```json 代码块包裹），包含以下字段：\n"
            "intent, title, description, start_time, end_time, deadline, offset_minutes, rrule_str, remind_advance_minutes, snooze_minutes, clarification（缺失项填 null）。\n"
            f"被引用任务原时间：{reference_time.isoformat() if reference_time else '无'}。仅改时刻保留原日期，仅改日期保留原时刻。\n"
            "遇到否定、多个候选时间或缺失关键信息时，返回 unknown 和 clarification，禁止猜测。\n"
            "核心规则：\n"
            "1. intent 取值只能是：create_schedule, create_memo_ddl, modify_task, complete_task, cancel_task, query_pending, unknown。\n"
            "2. 当 has_reply=True（用户引用了某条已有事项）时：用户的自然语言（如'截止时间是11-07 11:52'、'改到明天下午3点'、'提前2小时提醒'）是在修改该事项！此时 intent 必须为 modify_task，将新时间填入 start_time 和 deadline，end_time 填 null，title 填 null。\n"
            "3. 当文本包含起止时间区间且属于作业/练习/测验/实验/提交任务（如 '作答时间:10-27 11:52至11-07 11:52'），或包含'截止/最晚/最迟/DDL/前完成/前交'时：intent 必须为 create_memo_ddl，取截止时间（或区间的【结束时间】11-07 11:52）填入 deadline，start_time 和 end_time 必须填 null！\n"
            "4. 普通单时间点日程（如'明天上午11点联系吉祥航空留个座位'、'半小时后提醒我开会'）intent 设为 create_schedule，将提醒时间填入 start_time，end_time 必须填 null！只有用户明确说出起止时间段的短时会议（如'明天14:00至15:30开组会'）才同时填 start_time 与 end_time（且 end_time 必须晚于 start_time）。\n"
            "5. 若用户表达相对当前时间的偏移（如'半个小时后'、'45分钟后'），把正整数分钟填入 offset_minutes，同时计算 ISO8601 时间填入 start_time 或 deadline。\n"
            "6. 具体日期时刻请转为带时区偏移的 ISO8601 格式（如 2026-11-07T11:52:00+08:00）；若未写年份则默认为当前年份。\n"
            "7. 每天/每周等周期转为 RFC5545 RRULE 字符串（不含 RRULE: 前缀，如 FREQ=DAILY）；remind_advance_minutes 为非负整数列表（如 [1440, 720]）或 null。"
        )
        try:
            base_url = str(config_manager.get("llm_base_url") or "https://open.bigmodel.cn/api/paas/v4/").strip().rstrip("/")
            endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
            timeout_sec = float(config_manager.get("llm_timeout_seconds", 30) or 30)
            req_payload = {
                "model": str(config_manager.get("llm_model", "glm-4-flash")).strip(),
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                "temperature": 0.1,
            }
            status_code, resp_text = await asyncio.to_thread(
                _sync_post_chat_completions, endpoint, str(key), req_payload, timeout_sec
            )
            if status_code != 200:
                raise RuntimeError(f"HTTP {status_code}: {resp_text[:200]}")
            resp_data = json.loads(resp_text)
            choices = resp_data.get("choices") or []
            content = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I | re.S).strip()
            match_json = re.search(r"\{.*\}", content, flags=re.S)
            if match_json:
                content = match_json.group(0)
            payload = json.loads(content or "{}")
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")

            if isinstance(payload.get("intent"), str):
                payload["intent"] = payload["intent"].strip().lower()

            offset_val = payload.pop("offset_minutes", None)
            if isinstance(offset_val, (int, float)) and offset_val > 0:
                computed_dt = now + timedelta(minutes=int(offset_val))
                if payload.get("intent") == "create_memo_ddl":
                    payload["deadline"] = computed_dt
                elif payload.get("intent") == "create_schedule":
                    payload["start_time"] = computed_dt
                elif payload.get("intent") == "modify_task" and not payload.get("snooze_minutes"):
                    payload["start_time"] = payload["deadline"] = computed_dt

            if isinstance(payload.get("remind_advance_minutes"), (int, float)):
                payload["remind_advance_minutes"] = [int(payload["remind_advance_minutes"])]

            for dt_field in ("start_time", "end_time", "deadline"):
                val = payload.get(dt_field)
                if isinstance(val, str) and val.strip() and "T" not in val:
                    cn_dt = _parse_cn_datetime(val, now)
                    if cn_dt is not None:
                        payload[dt_field] = cn_dt

            parsed_result = NLUResult(**payload)
            for field in ("start_time", "end_time", "deadline"):
                value = getattr(parsed_result, field)
                if value is not None:
                    setattr(parsed_result, field, value.replace(tzinfo=now.tzinfo) if value.tzinfo is None else value.astimezone(now.tzinfo))
            # The model does not control deferred local expressions or task IDs.
            parsed_result.time_expression = None
            result = self._normalize_llm_result(parsed_result, text, has_reply, now)
            if not has_reply and not result.title and result.intent in {IntentType.MODIFY_TASK, IntentType.COMPLETE_TASK, IntentType.CANCEL_TASK}:
                return NLUResult(intent=IntentType.UNKNOWN)
            return result
        except Exception as exc:
            logger.warning("NLU LLM request or validation failed (%s: %s)", type(exc).__name__, exc)
            return NLUResult(intent=IntentType.UNKNOWN)

    async def test_llm_connection(self, base_url: str, api_key: str, model: str) -> tuple[bool, str, int]:
        started = time.perf_counter()
        try:
            if not base_url or not api_key or not model:
                raise ValueError("请填写完整的 Base URL、API Key 与模型名称")
            clean_base = base_url.strip().rstrip("/")
            endpoint = clean_base if clean_base.endswith("/chat/completions") else f"{clean_base}/chat/completions"
            req_payload = {
                "model": model.strip(),
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 16,
            }
            status_code, resp_text = await asyncio.to_thread(
                _sync_post_chat_completions, endpoint, api_key.strip(), req_payload, 20.0
            )
            if status_code != 200:
                err_detail = resp_text[:160]
                return False, f"HTTP {status_code}: {err_detail}", int((time.perf_counter() - started) * 1000)
            data = json.loads(resp_text)
            if not data.get("choices"):
                raise ValueError("Empty model response")
            return True, "模型连接成功", int((time.perf_counter() - started) * 1000)
        except Exception as exc:
            return False, f"模型连接失败（{type(exc).__name__}: {exc}）", int((time.perf_counter() - started) * 1000)


nlu_engine = NLUEngine()
