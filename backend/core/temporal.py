"""Shared, deterministic temporal grammar. No model calls or system clock reads.

Recognition and resolution use the same grammar; callers supply the clock and
optionally the existing task time. Invalid expressions never get repaired.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta

NUM = r"(?:\d{1,2}|[零〇一二两三四五六七八九十]+)"
PERIOD = r"(?:凌晨|早上|上午|中午|下午|傍晚|晚上|晚间)"
DATE = (
    r"(?:(?:\d{4}\s*[年/.-])?\d{1,2}\s*(?:月|[./-])\s*\d{1,2}\s*[日号]?"
    r"|大后天|后天|明天|明日|今天|今日"
    r"|(?:下下|下|本|这)?(?:周|星期|礼拜)[一二三四五六日天]"
    r"|[零〇一二两三四五六七八九十\d]+天后)"
)
CLOCK = rf"(?:{PERIOD}\s*)?{NUM}\s*(?::\s*\d{{2}}(?::\s*\d{{2}})?|[点时](?:\s*(?:半|一刻|三刻|{NUM}\s*分?))?)"
TEMPORAL_PATTERN = rf"(?:{DATE}(?:\s*(?:的)?\s*{CLOCK})?|{CLOCK})"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def number(text: str) -> float:
    text = text.strip()
    if text == "半":
        return 0.5
    if text.endswith("个半"):
        return number(text[:-2]) + 0.5
    try:
        return float(text)
    except ValueError:
        digits = dict(zip("零〇一二两三四五六七八九", [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
        total, current = 0, 0
        for char in text:
            if char in digits:
                current = digits[char]
            elif char in "十百":
                total += (current or 1) * (10 if char == "十" else 100)
                current = 0
            else:
                raise ValueError("Unsupported number")
        return float(total + current)


def parse_datetime(expr: str, now: datetime, default_date: datetime | None = None,
                   *, reference: datetime | None = None) -> datetime | None:
    """default_date is a range anchor; reference is a task being edited.

    Date-only edits retain the task clock; clock-only edits retain its date.
    Date-only creation uses 23:59. Yearless dates use the current year (next
    year only when over 60 days past, preserving pasted notice windows).
    Bare hours are 24-hour values, never silently guessed as afternoon.
    """
    s = normalize(expr).strip(" ，。!?;、\t\r\n")
    rel = re.fullmatch(r"(?P<n>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+(?:个半)?|半)\s*个?\s*(?P<u>分钟|分|小时|钟头|天)(?:之)?后", s)
    if rel:
        minutes = number(rel['n']) * {"分钟": 1, "分": 1, "小时": 60, "钟头": 60, "天": 1440}[rel['u']]
        return now + timedelta(minutes=minutes) if 0 < minutes <= 5256000 else None
    if not re.fullmatch(TEMPORAL_PATTERN, s):
        return None
    try:
        base = (default_date or reference or now).date()
        dm = re.match(DATE, s)
        rest = s
        if dm:
            date_text = dm.group().strip()
            rest = s[dm.end():].strip().removeprefix("的").strip()
            md = re.fullmatch(r"(?:(\d{4})\s*[年/.-])?(\d{1,2})\s*(?:月|[./-])\s*(\d{1,2})\s*[日号]?", date_text)
            wd = re.fullmatch(r"(下下|下|本|这)?(?:周|星期|礼拜)([一二三四五六日天])", date_text)
            if md:
                year = int(md[1]) if md[1] else now.year
                base = now.replace(year=year, month=int(md[2]), day=int(md[3])).date()
                if not md[1] and (now.date() - base).days > 60:
                    base = base.replace(year=year + 1)
            elif wd:
                weekday = "一二三四五六日".index(wd[2].replace("天", "日"))
                offset = weekday - now.weekday()
                if wd[1] in ("下", "下下"):
                    offset += 7 if wd[1] == "下" else 14
                elif not wd[1] and offset < 0:
                    offset += 7
                base = (now + timedelta(days=offset)).date()
            elif date_text.endswith("天后"):
                base = (now + timedelta(days=number(date_text[:-2]))).date()
            else:
                days = {"今天": 0, "今日": 0, "明天": 1, "明日": 1, "后天": 2, "大后天": 3}[date_text]
                base = (now + timedelta(days=days)).date()
        if not rest:
            hour, minute, second = (reference.hour, reference.minute, reference.second) if reference else (23, 59, 0)
        else:
            tm = re.fullmatch(rf"(?P<p>{PERIOD})?\s*(?P<h>{NUM})\s*(?::\s*(?P<m>\d{{2}})(?::\s*(?P<s>\d{{2}}))?|[点时](?:\s*(?P<cn>半|一刻|三刻|{NUM})\s*分?)?)", rest)
            if tm is None:
                return None
            hour = int(number(tm['h']))
            cn = tm['cn']
            minute = int(tm['m']) if tm['m'] else ({"半": 30, "一刻": 15, "三刻": 45}[cn] if cn in ("半", "一刻", "三刻") else int(number(cn)) if cn else 0)
            second = int(tm['s'] or 0)
            period = tm['p']
            if period and hour > 12 and period in ("凌晨", "早上", "上午"):
                return None
            if period in ("下午", "傍晚", "晚上", "晚间") and hour < 12:
                hour += 12
            elif period == "中午" and hour < 11:
                hour += 12
            elif period == "凌晨" and hour == 12:
                hour = 0
        value = datetime(base.year, base.month, base.day, hour, minute, second, tzinfo=now.tzinfo)
        if not dm and not default_date and not reference and value <= now:
            value += timedelta(days=1)
        return value
    except (ValueError, OverflowError):
        return None
