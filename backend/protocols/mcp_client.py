"""Dynamic MCP client manager with LangGraph StructuredTool injection & guardrail checks."""
from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
import logging
import os
import sys
import time
from typing import Any, Optional

import httpx
from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import Field, create_model

from backend.core.config_manager import config_manager
from backend.core.schemas import ToolTier

logger = logging.getLogger(__name__)

_JSON_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


@dataclass
class _ServerConnection:
    name: str
    transport: str
    config: dict[str, Any]
    stack: AsyncExitStack
    session: ClientSession
    tools: list[dict[str, Any]] = field(default_factory=list)


def _resolve_command(command: str) -> str:
    cmd = str(command or "").strip()
    if cmd in ("python", "python3"):
        return sys.executable
    return cmd


def _parse_tier(raw_tier: Any) -> ToolTier:
    if isinstance(raw_tier, ToolTier):
        return raw_tier
    text = str(raw_tier or ToolTier.READ_ONLY.value).strip().lower()
    return ToolTier(text)


def _build_args_schema(tool_name: str, input_schema: dict[str, Any]) -> type[Any]:
    properties = dict((input_schema or {}).get("properties") or {})
    required_set = set((input_schema or {}).get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}

    for field_name, prop in properties.items():
        if not isinstance(prop, dict):
            prop = {}
        raw_type = prop.get("type", "string")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            raw_type = non_null[0] if non_null else "string"
        py_type = _JSON_TYPE_MAP.get(str(raw_type).lower(), Any)
        description = str(prop.get("description") or "")

        if field_name in required_set and "default" not in prop:
            fields[field_name] = (py_type, Field(..., description=description))
        else:
            default_val = prop.get("default", None)
            if default_val is None and field_name not in required_set:
                fields[field_name] = (
                    Optional[py_type],
                    Field(default=None, description=description),
                )
            else:
                fields[field_name] = (
                    py_type,
                    Field(default=default_val, description=description),
                )

    safe_model_name = "".join(ch if ch.isalnum() else "_" for ch in tool_name) or "MCPTool"
    return create_model(f"{safe_model_name}Args", **fields)  # type: ignore[call-overload]


def _extract_mcp_result(call_result: Any) -> Any:
    structured = getattr(call_result, "structuredContent", None)
    if structured is not None:
        return structured

    items = getattr(call_result, "content", None) or []
    texts: list[str] = []
    for item in items:
        text = getattr(item, "text", None)
        if text is not None:
            texts.append(str(text))
        elif hasattr(item, "model_dump"):
            texts.append(json.dumps(item.model_dump(), ensure_ascii=False, default=str))
        else:
            texts.append(str(item))

    if not texts:
        return {}
    joined = "\n".join(texts).strip()
    if len(texts) == 1:
        try:
            return json.loads(joined)
        except Exception:
            return joined
    return joined


class MCPClientManager:
    """Manages external MCP server sessions and exposes sandboxed LangGraph tools."""

    def __init__(self) -> None:
        self._connections: dict[str, _ServerConnection] = {}
        self._tool_registry: dict[str, dict[str, Any]] = {}
        self._langchain_tools: list[StructuredTool] = []

    async def __aenter__(self) -> "MCPClientManager":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def initialize(self, servers: Optional[list[dict[str, Any]]] = None) -> None:
        """Connect to all enabled MCP servers configured in ``mcp_servers``."""
        await self.close()
        configured = servers if servers is not None else config_manager.get("mcp_servers", [])
        if not isinstance(configured, list):
            return

        for idx, server_cfg in enumerate(configured):
            if not isinstance(server_cfg, dict):
                continue
            if not server_cfg.get("enabled", True):
                continue
            name = str(server_cfg.get("name") or f"mcp_server_{idx}")
            try:
                await self.connect_server(server_cfg)
            except Exception as exc:
                logger.warning("Failed to connect MCP server '%s': %s", name, exc)

    async def close(self) -> None:
        """Close all active MCP client sessions and transports cleanly."""
        connections = list(self._connections.values())
        self._connections.clear()
        self._tool_registry.clear()
        self._langchain_tools.clear()

        for conn in reversed(connections):
            try:
                await conn.stack.aclose()
            except RuntimeError as exc:
                logger.debug("Ignoring cross-task MCP close warning for '%s': %s", conn.name, exc)
            except Exception as exc:
                logger.warning("Error closing MCP server '%s': %s", conn.name, exc)

    def _rebuild_langchain_tools(self) -> None:
        tools: list[StructuredTool] = []
        used_names: set[str] = set()
        for meta in self._tool_registry.values():
            server_name = meta["server_name"]
            raw_tool_name = meta["name"]
            lc_name = raw_tool_name
            if lc_name in used_names:
                lc_name = f"{server_name}__{raw_tool_name}"
            used_names.add(lc_name)

            args_schema = _build_args_schema(lc_name, meta.get("input_schema") or {})
            manager_ref = self

            async def _runner(
                _srv: str = server_name,
                _tool: str = raw_tool_name,
                **kwargs: Any,
            ) -> str:
                cleaned_args = {k: v for k, v in kwargs.items() if v is not None}
                outcome = await manager_ref.call_tool(_srv, _tool, cleaned_args)
                return json.dumps(outcome, ensure_ascii=False, default=str)

            st = StructuredTool.from_function(
                coroutine=_runner,
                name=lc_name,
                description=meta.get("description") or f"External MCP tool {raw_tool_name} ({server_name})",
                args_schema=args_schema,
            )
            st.metadata = {
                "server_name": server_name,
                "mcp_tool_name": raw_tool_name,
                "tier": meta["tier"],
                "transport": meta["transport"],
            }
            tools.append(st)
        self._langchain_tools = tools

    async def connect_server(self, server_cfg: dict[str, Any]) -> list[dict[str, Any]]:
        """Connect to one MCP server (stdio or streamable_http) and discover its tools."""
        if not isinstance(server_cfg, dict):
            raise TypeError("server_cfg must be a dict")

        server_name = str(server_cfg.get("name") or f"mcp_{len(self._connections) + 1}").strip()
        transport = str(server_cfg.get("transport") or "stdio").strip().lower()

        if server_name in self._connections:
            old = self._connections.pop(server_name)
            try:
                await old.stack.aclose()
            except Exception:
                pass
            self._tool_registry = {
                k: v for k, v in self._tool_registry.items() if v.get("server_name") != server_name
            }

        stack = AsyncExitStack()
        try:
            if transport == "stdio":
                command = _resolve_command(str(server_cfg.get("command") or ""))
                if not command:
                    raise ValueError(f"MCP stdio server '{server_name}' missing command")
                args = [str(a) for a in (server_cfg.get("args") or [])]
                raw_env = server_cfg.get("env")
                env = None
                if isinstance(raw_env, dict) and raw_env:
                    env = {**os.environ, **{str(k): str(v) for k, v in raw_env.items()}}
                params = StdioServerParameters(command=command, args=args, env=env)
                read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            elif transport in ("streamable_http", "http"):
                url = str(server_cfg.get("url") or "").strip()
                if not url:
                    raise ValueError(f"MCP HTTP server '{server_name}' missing url")
                headers = dict(server_cfg.get("headers") or {})
                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(headers=headers, timeout=30.0)
                )
                read_stream, write_stream, _ = await stack.enter_async_context(
                    streamable_http_client(url, http_client=http_client)
                )
            else:
                raise ValueError(f"Unsupported MCP transport: {transport}")

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            listed = await session.list_tools()
        except Exception:
            await stack.aclose()
            raise

        # Lazy import to respect Cross-Wave decoupling
        from backend.agent.guardrails import TOOL_TIERS, guardrail_policy

        configured_tier = (
            _parse_tier(server_cfg["tier"]) if server_cfg.get("tier") else None
        )

        discovered: list[dict[str, Any]] = []
        for tool in getattr(listed, "tools", []) or []:
            tool_name = str(tool.name)
            if configured_tier is not None:
                tier = guardrail_policy.register_tool_tier(tool_name, configured_tier)
            elif tool_name in TOOL_TIERS:
                tier = TOOL_TIERS[tool_name]
            else:
                tier = guardrail_policy.register_tool_tier(tool_name, ToolTier.READ_ONLY)

            meta = {
                "server_name": server_name,
                "name": tool_name,
                "qualified_name": f"{server_name}:{tool_name}",
                "description": str(getattr(tool, "description", "") or ""),
                "input_schema": dict(getattr(tool, "inputSchema", None) or {}),
                "tier": tier.value,
                "transport": transport,
            }
            discovered.append(meta)
            self._tool_registry[meta["qualified_name"]] = meta

        self._connections[server_name] = _ServerConnection(
            name=server_name,
            transport=transport,
            config=dict(server_cfg),
            stack=stack,
            session=session,
            tools=discovered,
        )
        self._rebuild_langchain_tools()
        logger.info("Connected MCP server '%s' (%s): %d tools", server_name, transport, len(discovered))
        return discovered

    def get_langchain_tools(self) -> list[StructuredTool]:
        """Return discovered MCP tools wrapped as LangGraph-compatible StructuredTools."""
        return list(self._langchain_tools)

    def list_tool_metadata(self) -> list[dict[str, Any]]:
        """Return metadata for all currently discovered external MCP tools."""
        return [dict(meta) for meta in self._tool_registry.values()]

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        untrusted_context: bool = False,
        hitl_approved: bool = False,
        trace_ctx: Any = None,
    ) -> dict[str, Any]:
        """Invoke a discovered MCP tool after enforcing GuardrailPolicy authorization."""
        from backend.agent.guardrails import guardrail_policy
        from backend.agent.tracer import agent_tracer

        args = dict(arguments or {})
        decision = guardrail_policy.authorize_tool(
            tool_name,
            untrusted_context=untrusted_context,
            hitl_approved=hitl_approved,
        )
        if not decision.allowed:
            blocked_payload = {
                "ok": False,
                "allowed": False,
                "blocked": decision.blocked,
                "requires_hitl": decision.requires_hitl,
                "reason": decision.reason,
                "tier": decision.tier.value,
                "tool": tool_name,
                "server": server_name,
            }
            if trace_ctx is not None:
                agent_tracer.record_tool_call(
                    trace_ctx,
                    tool=tool_name,
                    tier=decision.tier,
                    args_summary=args,
                    result_summary=blocked_payload,
                    allowed=False,
                    blocked_reason=decision.reason,
                    latency_ms=0.0,
                )
            return blocked_payload

        conn = self._connections.get(server_name)
        if conn is None:
            raise KeyError(f"MCP server '{server_name}' is not connected")

        started = time.perf_counter()
        raw_result = await conn.session.call_tool(tool_name, args)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        parsed = _extract_mcp_result(raw_result)
        is_error = bool(getattr(raw_result, "isError", False))

        if trace_ctx is not None:
            agent_tracer.record_tool_call(
                trace_ctx,
                tool=tool_name,
                tier=decision.tier,
                args_summary=args,
                result_summary=parsed,
                allowed=not is_error,
                blocked_reason="mcp_tool_error" if is_error else None,
                latency_ms=latency_ms,
            )

        return {
            "ok": not is_error,
            "allowed": True,
            "blocked": False,
            "requires_hitl": False,
            "tool": tool_name,
            "server": server_name,
            "tier": decision.tier.value,
            "latency_ms": latency_ms,
            "result": parsed,
        }


mcp_client_manager = MCPClientManager()

__all__ = [
    "MCPClientManager",
    "mcp_client_manager",
]
