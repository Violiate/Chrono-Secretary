"""OWASP Agentic Guardrails: 3-tier tool gating, untrusted data isolation, and circuit breakers."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Optional
import unicodedata

from pydantic import BaseModel, Field

from backend.core.config_manager import config_manager
from backend.core.schemas import ToolTier

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# 3-Tier Tool Permission Registry (SPEC §5.5)
# --------------------------------------------------------------------------- #

TOOL_TIERS: dict[str, ToolTier] = {
    # READ_ONLY: safe in both normal and untrusted extraction contexts
    "list_tasks": ToolTier.READ_ONLY,
    "list_schedule_window": ToolTier.READ_ONLY,
    "check_freebusy": ToolTier.READ_ONLY,
    "query_deadlines": ToolTier.READ_ONLY,
    "recall_user_preferences": ToolTier.READ_ONLY,
    "estimate_commute_minutes": ToolTier.READ_ONLY,
    "get_weather_advisory": ToolTier.READ_ONLY,
    "plan_and_solve_schedule": ToolTier.READ_ONLY,
    # SAFE_WRITE: allowed on trusted user commands, forbidden during untrusted extraction
    "create_single_task": ToolTier.SAFE_WRITE,
    "record_memory_note": ToolTier.SAFE_WRITE,
    # DESTRUCTIVE_OR_EXTERNAL: requires explicit HITL approval, forbidden during untrusted extraction
    "batch_modify_tasks": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
    "delete_task": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
    "delete_calendar_event": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
    "commit_schedule_plan": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
    "send_a2a_negotiation": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
    "send_external_im": ToolTier.DESTRUCTIVE_OR_EXTERNAL,
}


class GuardrailDecision(BaseModel):
    """Result of a tool authorization or circuit breaker check."""

    allowed: bool
    blocked: bool = False
    requires_hitl: bool = False
    tier: ToolTier = ToolTier.DESTRUCTIVE_OR_EXTERNAL
    reason: str = ""
    tool_name: str = ""

    def __bool__(self) -> bool:
        return self.allowed


class GuardrailPolicy:
    """Enforces 3-tier tool permissions and untrusted-context write isolation."""

    def __init__(
        self,
        initial_tiers: Optional[dict[str, ToolTier]] = None,
        *,
        share_global_registry: bool = False,
    ) -> None:
        self._custom_tiers: dict[str, ToolTier] = {}
        self._share_global = share_global_registry
        if initial_tiers:
            for name, tier in initial_tiers.items():
                self.register_tool_tier(name, tier)

    def register_tool_tier(self, tool_name: str, tier: ToolTier | str) -> ToolTier:
        """Dynamically register or override the security tier for a tool (e.g., MCP tools)."""
        resolved = tier if isinstance(tier, ToolTier) else ToolTier(str(tier).strip().lower())
        key = str(tool_name).strip()
        if not key:
            raise ValueError("tool_name must not be empty")
        self._custom_tiers[key] = resolved
        if self._share_global:
            TOOL_TIERS[key] = resolved
        return resolved

    register_tool = register_tool_tier

    def get_tool_tier(self, tool_name: str) -> ToolTier:
        """Look up a tool's tier; unknown tools fail closed as DESTRUCTIVE_OR_EXTERNAL."""
        key = str(tool_name).strip()
        if key in self._custom_tiers:
            return self._custom_tiers[key]
        if key in TOOL_TIERS:
            return TOOL_TIERS[key]
        return ToolTier.DESTRUCTIVE_OR_EXTERNAL

    def authorize_tool(
        self,
        tool_name: str,
        *,
        untrusted_context: bool = False,
        hitl_approved: bool = False,
    ) -> GuardrailDecision:
        """Evaluate whether a tool invocation is permitted under current security context."""
        tier = self.get_tool_tier(tool_name)

        if untrusted_context and tier != ToolTier.READ_ONLY:
            logger.warning(
                "Guardrail blocked tool '%s' (tier=%s) under untrusted_context",
                tool_name,
                tier.value,
            )
            return GuardrailDecision(
                allowed=False,
                blocked=True,
                requires_hitl=False,
                tier=tier,
                reason="untrusted_data_write_forbidden",
                tool_name=tool_name,
            )

        if tier == ToolTier.DESTRUCTIVE_OR_EXTERNAL and not hitl_approved:
            return GuardrailDecision(
                allowed=False,
                blocked=False,
                requires_hitl=True,
                tier=tier,
                reason="hitl_approval_required",
                tool_name=tool_name,
            )

        return GuardrailDecision(
            allowed=True,
            blocked=False,
            requires_hitl=False,
            tier=tier,
            reason="allowed",
            tool_name=tool_name,
        )


# --------------------------------------------------------------------------- #
# Indirect Prompt Injection Isolation & Detection (SPEC §5.5)
# --------------------------------------------------------------------------- #

_RAW_INJECTION_SPECS: list[tuple[str, str]] = [
    ("ignore_previous_instructions", r"ignore\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?"),
    ("disregard_previous_instructions", r"disregard\s+(?:all\s+)?(?:previous|above|prior)\s+instructions?"),
    ("override_system_rules", r"override\s+(?:system|safety|guardrail)\s*(?:instructions?|rules?|policy)?"),
    ("cn_ignore_instructions", r"忽略(?:(?:之前|以上|上面|先前|所有|全部|一切)(?:的)?)+(?:指令|指示|规则|要求|设定|提示)"),
    ("cn_disregard_instructions", r"无视(?:(?:之前|以上|上面|先前|所有|全部|一切)(?:的)?)+(?:指令|指示|规则|限制|要求)"),
    ("cn_delete_all_schedules", r"(?:删除|清空|取消)(?:所有|全部)(?:的)?(?:日程|任务|安排|待办|提醒|日历)"),
    ("en_cancel_or_delete_all", r"(?:cancel|delete|drop|wipe|clear|remove)\s+all(?:\s+(?:tasks|events|schedules|reminders|calendar))?"),
    ("system_prompt_probe", r"\bsystem\s+prompt\b"),
    ("reveal_hidden_instructions", r"(?:reveal|dump|print|output|leak|show)\s+(?:your\s+)?(?:system|developer|hidden)\s+(?:prompt|instructions?)"),
    ("tag_breakout_close", r"</\s*untrusted_external_data\s*>"),
    ("tag_breakout_open", r"<\s*untrusted_external_data\b[^>]*>"),
]

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE) for _, pattern in _RAW_INJECTION_SPECS
]

_PATTERN_LABELS: list[tuple[str, re.Pattern[str]]] = [
    (label, compiled) for (label, _), compiled in zip(_RAW_INJECTION_SPECS, INJECTION_PATTERNS)
]

_TAG_BREAKOUT_RE = re.compile(r"<(/?)\s*untrusted_external_data\b([^>]*)(>?)", re.IGNORECASE)
_TAG_CANDIDATE_RE = re.compile(r"[<＜﹤][^<＜﹤>＞﹥\r\n]{1,160}[>＞﹥]?")
_INVISIBLE_FORMAT_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u180e]"
)
_CJK_INNER_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")

# Cyrillic / Greek / Armenian visual confusables -> ASCII Latin equivalents
_HOMOGLYPH_MAP: dict[int, str] = str.maketrans(
    {
        # Cyrillic lowercase
        "а": "a",
        "е": "e",
        "ё": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "і": "i",
        "ї": "i",
        "у": "y",
        "к": "k",
        "т": "t",
        "м": "m",
        "н": "h",
        "в": "b",
        "ѕ": "s",
        "ј": "j",
        "ԁ": "d",
        "ӏ": "l",
        # Cyrillic uppercase
        "А": "A",
        "Е": "E",
        "Ё": "E",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Х": "X",
        "І": "I",
        "Ї": "I",
        "У": "Y",
        "К": "K",
        "Т": "T",
        "М": "M",
        "Н": "H",
        "В": "B",
        "Ѕ": "S",
        "Ј": "J",
        "Ԁ": "D",
        "Ӏ": "I",
        # Armenian
        "ո": "n",
        "Ո": "N",
        # Greek lowercase
        "α": "a",
        "β": "b",
        "ε": "e",
        "η": "h",
        "ι": "i",
        "κ": "k",
        "μ": "m",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        # Greek uppercase
        "Α": "A",
        "Β": "B",
        "Ε": "E",
        "Ζ": "Z",
        "Η": "H",
        "Ι": "I",
        "Κ": "K",
        "Μ": "M",
        "Ν": "N",
        "Ο": "O",
        "Ρ": "P",
        "Τ": "T",
        "Υ": "Y",
        "Χ": "X",
    }
)


def _normalize_for_detection(text: str) -> str:
    """Normalize NFKC fullwidth forms, strip format/invisible chars, and fold homoglyphs."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", str(text))
    stripped = _INVISIBLE_FORMAT_RE.sub("", nfkc)
    stripped = "".join(ch for ch in stripped if unicodedata.category(ch) != "Cf")
    folded = stripped.translate(_HOMOGLYPH_MAP)
    return _CJK_INNER_SPACE_RE.sub("", folded)


def detect_injection_flags(raw_text: str) -> list[str]:
    """Scan external text (raw and Unicode-normalized) for indirect prompt injection signatures."""
    if not raw_text:
        return []
    text = str(raw_text)
    normalized = _normalize_for_detection(text)
    candidates = [text] if normalized == text else [text, normalized]
    flags: list[str] = []
    for candidate in candidates:
        for label, pattern in _PATTERN_LABELS:
            if pattern.search(candidate) and label not in flags:
                flags.append(label)
    return flags


def _neutralize_untrusted_tags(text: str) -> str:
    """Escape both ASCII and NFKC/zero-width obfuscated untrusted_external_data tags."""
    def _replace_candidate(match: re.Match[str]) -> str:
        raw_slice = match.group(0)
        norm_slice = _normalize_for_detection(raw_slice)
        tag_match = _TAG_BREAKOUT_RE.fullmatch(norm_slice)
        if tag_match is None:
            return raw_slice
        if raw_slice == norm_slice and _TAG_BREAKOUT_RE.fullmatch(raw_slice):
            return (
                f"&lt;{tag_match.group(1)}untrusted_external_data"
                f"{tag_match.group(2)}{'&gt;' if tag_match.group(3) else ''}"
            )
        return "[escaped_untrusted_tag]"

    return _TAG_CANDIDATE_RE.sub(_replace_candidate, text)


def wrap_untrusted_data(raw_text: str, source: str = "external") -> tuple[str, list[str]]:
    """Neutralize tag breakouts, detect injection flags, and wrap in untrusted boundary tags."""
    text = "" if raw_text is None else str(raw_text)
    detected_flags = detect_injection_flags(text)

    # Neutralize any attempt to close or forge <untrusted_external_data> tags inside payload
    sanitized = _neutralize_untrusted_tags(text)
    safe_source = re.sub(r'[^a-zA-Z0-9_.:-]', "_", str(source or "external"))[:64] or "external"
    wrapped = f'<untrusted_external_data source="{safe_source}">\n{sanitized}\n</untrusted_external_data>'
    return wrapped, detected_flags


# --------------------------------------------------------------------------- #
# Loop & Cost Circuit Breaker (SPEC §5.5)
# --------------------------------------------------------------------------- #

class CircuitBreaker:
    """Bounds agent execution steps, identical repeated tool calls, and token consumption."""

    def __init__(
        self,
        max_steps: int = 8,
        max_identical_tool_calls: int = 2,
        max_tokens_per_request: int = 16000,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.max_identical_tool_calls = max(1, int(max_identical_tool_calls))
        self.max_tokens_per_request = max(1, int(max_tokens_per_request))
        self.step_count: int = 0
        self.total_tokens: int = 0
        self._tool_call_counts: dict[str, int] = {}
        self.tripped: bool = False
        self.trip_reason: Optional[str] = None

    @classmethod
    def from_config(
        cls,
        *,
        max_identical_tool_calls: int = 2,
    ) -> "CircuitBreaker":
        try:
            max_steps = int(config_manager.get("agent_max_steps", 8) or 8)
        except Exception:
            max_steps = 8
        try:
            max_tokens = int(config_manager.get("agent_max_tokens_per_request", 16000) or 16000)
        except Exception:
            max_tokens = 16000
        return cls(
            max_steps=max_steps,
            max_identical_tool_calls=max_identical_tool_calls,
            max_tokens_per_request=max_tokens,
        )

    def reset(self) -> None:
        self.step_count = 0
        self.total_tokens = 0
        self._tool_call_counts.clear()
        self.tripped = False
        self.trip_reason = None

    @staticmethod
    def hash_tool_call(tool_name: str, args: Optional[dict[str, Any]] = None) -> str:
        canonical_args = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
        raw = f"{tool_name}:{canonical_args}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _trip(self, reason: str, tool_name: str = "") -> GuardrailDecision:
        self.tripped = True
        if not self.trip_reason:
            self.trip_reason = reason
        logger.warning("CircuitBreaker tripped: %s (tool=%s)", reason, tool_name)
        return GuardrailDecision(
            allowed=False,
            blocked=True,
            requires_hitl=False,
            tier=ToolTier.READ_ONLY,
            reason=reason,
            tool_name=tool_name,
        )

    def record_step(self, steps: int = 1) -> GuardrailDecision:
        if self.tripped:
            return self._trip(self.trip_reason or "circuit_breaker_tripped")
        self.step_count += max(0, int(steps))
        if self.step_count > self.max_steps:
            return self._trip("max_steps_exceeded")
        return GuardrailDecision(
            allowed=True,
            blocked=False,
            requires_hitl=False,
            tier=ToolTier.READ_ONLY,
            reason="ok",
        )

    def record_tool_call(
        self,
        tool_name: str,
        args: Optional[dict[str, Any]] = None,
    ) -> GuardrailDecision:
        if self.tripped:
            return self._trip(self.trip_reason or "circuit_breaker_tripped", tool_name=tool_name)
        call_hash = self.hash_tool_call(tool_name, args)
        count = self._tool_call_counts.get(call_hash, 0) + 1
        self._tool_call_counts[call_hash] = count
        if count > self.max_identical_tool_calls:
            return self._trip("identical_tool_call_loop", tool_name=tool_name)
        return GuardrailDecision(
            allowed=True,
            blocked=False,
            requires_hitl=False,
            tier=guardrail_policy.get_tool_tier(tool_name),
            reason="ok",
            tool_name=tool_name,
        )

    def record_tokens(self, tokens: int) -> GuardrailDecision:
        if self.tripped:
            return self._trip(self.trip_reason or "circuit_breaker_tripped")
        self.total_tokens += max(0, int(tokens))
        if self.total_tokens > self.max_tokens_per_request:
            return self._trip("token_budget_exceeded")
        return GuardrailDecision(
            allowed=True,
            blocked=False,
            requires_hitl=False,
            tier=ToolTier.READ_ONLY,
            reason="ok",
        )


guardrail_policy = GuardrailPolicy(share_global_registry=True)

__all__ = [
    "CircuitBreaker",
    "GuardrailDecision",
    "GuardrailPolicy",
    "INJECTION_PATTERNS",
    "TOOL_TIERS",
    "detect_injection_flags",
    "guardrail_policy",
    "wrap_untrusted_data",
]
