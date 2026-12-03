"""基于 AsyncOpenAI + 连接池的异步 LLM 与 Embedding 客户端。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from typing import Any, Optional, TypeVar
from urllib.parse import urlparse

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel

from backend.core.config_manager import config_manager
from backend.core.schemas import LLMCallMetrics

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# 粗略每 1M token 价格表（美元），用于成本可观测性估算
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "glm-4-flash": (0.015, 0.015),
    "glm-4-plus": (0.70, 0.70),
    "glm-4": (1.40, 1.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}


def _estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    lower = (model or "").lower()
    in_price, out_price = (0.15, 0.60)
    for key, prices in _MODEL_PRICING_PER_1M.items():
        if key in lower:
            in_price, out_price = prices
            break
    cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
    return round(cost, 8)


def _is_local_base_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except Exception:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


def _extract_json_payload(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    if text.startswith("{") or text.startswith("["):
        return text
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        return text[start_obj : end_obj + 1]
    return text


def _should_retry_exception(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)):
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status is None:
            return False
        if status == 429 or status >= 500:
            return True
        # 400 / 401 / 403 / 404 / 422 等客户端错误绝不重试
        return False
    return False


class AsyncLLMClient:
    """支持配置热更新、连接池复用、指数退避重试与结构化输出的异步 LLM 客户端。"""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max(1, int(max_retries))
        self._http_client: Optional[httpx.AsyncClient] = None
        self._http_loop_id: Optional[int] = None
        self._clients: dict[tuple[str, str, float], AsyncOpenAI] = {}

    def _ensure_http_client(self) -> httpx.AsyncClient:
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = None

        if (
            self._http_client is None
            or self._http_client.is_closed
            or (loop_id is not None and self._http_loop_id not in (None, loop_id))
        ):
            if self._http_client is not None and not self._http_client.is_closed:
                # 旧事件循环若切换，清空客户端缓存避免跨 loop 复用连接池
                self._clients.clear()
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                follow_redirects=True,
            )
            self._http_loop_id = loop_id
        return self._http_client

    def _resolve_llm_settings(
        self,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> tuple[str, str, str, float]:
        resolved_base_url = (
            base_url
            or config_manager.get("llm_base_url")
            or os.environ.get("CHRONO_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://open.bigmodel.cn/api/paas/v4/"
        )
        resolved_api_key = (
            api_key
            or config_manager.get("llm_api_key")
            or os.environ.get("CHRONO_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or ""
        )
        resolved_model = (
            model
            or config_manager.get("llm_model")
            or os.environ.get("CHRONO_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "glm-4-flash"
        )
        raw_timeout = timeout if timeout is not None else config_manager.get("llm_timeout_seconds", 30)
        try:
            resolved_timeout = max(1.0, float(raw_timeout))
        except (TypeError, ValueError):
            resolved_timeout = 30.0
        return (
            str(resolved_base_url).strip(),
            str(resolved_api_key).strip(),
            str(resolved_model).strip(),
            resolved_timeout,
        )

    def _get_client(self, base_url: str, api_key: str, timeout: float) -> AsyncOpenAI:
        http_client = self._ensure_http_client()
        effective_key = api_key or ("local-placeholder" if _is_local_base_url(base_url) else "")
        if not effective_key:
            raise ValueError("LLM API key is not configured")

        cache_key = (base_url, effective_key, timeout)
        client = self._clients.get(cache_key)
        if client is None:
            client = AsyncOpenAI(
                api_key=effective_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,  # 由 chat_completion 统一控制抖动退避与指标统计
                http_client=http_client,
            )
            self._clients[cache_key] = client
        return client

    def is_configured(self) -> bool:
        base_url, api_key, _, _ = self._resolve_llm_settings()
        return bool(api_key) or _is_local_base_url(base_url)

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        response_format: Optional[dict[str, Any]] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> tuple[Any, LLMCallMetrics]:
        resolved_base_url, resolved_api_key, resolved_model, resolved_timeout = (
            self._resolve_llm_settings(
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout=timeout,
            )
        )
        client = self._get_client(resolved_base_url, resolved_api_key, resolved_timeout)

        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_exc: Optional[Exception] = None
        started = time.perf_counter()
        response: Any = None
        for attempt in range(self.max_retries):
            try:
                response = await client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                last_exc = exc
                if not _should_retry_exception(exc) or attempt >= self.max_retries - 1:
                    raise
                delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                logger.warning(
                    "LLM 调用遇到可重试异常 (attempt=%d/%d, delay=%.2fs): %s",
                    attempt + 1,
                    self.max_retries,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)

        if response is None and last_exc is not None:
            raise last_exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        model_used = str(getattr(response, "model", None) or resolved_model)

        metrics = LLMCallMetrics(
            model=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=_estimate_cost_usd(model_used, prompt_tokens, completion_tokens),
        )
        return response, metrics

    async def structured_output(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> tuple[T, LLMCallMetrics]:
        """请求严格结构化 JSON 输出并校验为 Pydantic 模型（支持 json_schema -> json_object 降级）。"""
        json_schema_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        accumulated = LLMCallMetrics(model=model or str(config_manager.get("llm_model") or "unknown"))

        def _merge_metrics(m: LLMCallMetrics) -> None:
            accumulated.model = m.model
            accumulated.prompt_tokens += m.prompt_tokens
            accumulated.completion_tokens += m.completion_tokens
            accumulated.total_tokens += m.total_tokens
            accumulated.latency_ms = round(accumulated.latency_ms + m.latency_ms, 2)
            accumulated.estimated_cost_usd = round(
                accumulated.estimated_cost_usd + m.estimated_cost_usd, 8
            )

        response = None
        try:
            response, m1 = await self.chat_completion(
                messages,
                response_format=json_schema_format,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )
            _merge_metrics(m1)
        except APIStatusError as exc:
            if getattr(exc, "status_code", None) not in (400, 404, 422):
                raise
            logger.info("Provider 不支持 json_schema，降级为 json_object: %s", exc)
            schema_hint = (
                "请严格仅输出符合以下 JSON Schema 的 JSON 对象，不要包含额外解释：\n"
                + json.dumps(schema.model_json_schema(), ensure_ascii=False)
            )
            fallback_msgs = [*messages, {"role": "system", "content": schema_hint}]
            try:
                response, m2 = await self.chat_completion(
                    fallback_msgs,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model=model,
                )
                _merge_metrics(m2)
            except APIStatusError as exc2:
                if getattr(exc2, "status_code", None) not in (400, 404, 422):
                    raise
                response, m3 = await self.chat_completion(
                    fallback_msgs,
                    response_format=None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model=model,
                )
                _merge_metrics(m3)

        content = ""
        if response and getattr(response, "choices", None):
            msg = response.choices[0].message
            content = getattr(msg, "content", "") or ""

        payload_str = _extract_json_payload(content)
        parsed_obj = json.loads(payload_str)
        validated = schema.model_validate(parsed_obj)
        return validated, accumulated

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """计算文本向量；未配置 embedding_model 或远端异常时返回空列表以便降级至 FTS5。"""
        if not texts:
            return []
        embedding_model = str(
            config_manager.get("embedding_model")
            or os.environ.get("CHRONO_EMBEDDING_MODEL")
            or ""
        ).strip()
        if not embedding_model:
            return []

        base_url = str(
            config_manager.get("embedding_base_url")
            or config_manager.get("llm_base_url")
            or os.environ.get("CHRONO_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://open.bigmodel.cn/api/paas/v4/"
        ).strip()
        api_key = str(
            config_manager.get("embedding_api_key")
            or config_manager.get("llm_api_key")
            or os.environ.get("CHRONO_EMBEDDING_API_KEY")
            or os.environ.get("CHRONO_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        raw_timeout = config_manager.get("llm_timeout_seconds", 30)
        try:
            timeout = max(1.0, float(raw_timeout))
        except (TypeError, ValueError):
            timeout = 30.0

        try:
            client = self._get_client(base_url, api_key, timeout)
            resp = await client.embeddings.create(model=embedding_model, input=list(texts))
            data = sorted(resp.data, key=lambda item: getattr(item, "index", 0))
            return [list(item.embedding) for item in data]
        except Exception as exc:
            logger.warning("Embedding 调用失败，已降级为 FTS5 检索: %s", exc)
            return []

    async def close(self) -> None:
        self._clients.clear()
        self._http_loop_id = None
        if self._http_client is not None:
            try:
                if not self._http_client.is_closed:
                    await self._http_client.aclose()
            except Exception:
                logger.debug("关闭 httpx 连接池时发生异常", exc_info=True)
            finally:
                self._http_client = None


llm_client = AsyncLLMClient()

__all__ = ["AsyncLLMClient", "llm_client"]
