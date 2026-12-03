"""Sprint 4 integration & E2E tests for MCP server/client and privacy-preserving A2A."""
from __future__ import annotations

import ast
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest

from fastapi import FastAPI
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
import uvicorn

from backend.core.config_manager import config_manager
from backend.core.database import configure_database, get_db_file
from backend.core.repository import repo
from backend.core.schemas import CalendarBusySlot, MemoryType, ToolTier
from backend.protocols.a2a_negotiator import (
    A2ANegotiatorService,
    PrivacyLeakageError,
    assert_zero_privacy_leakage,
    create_a2a_router,
    generate_human_fallback_card,
    initiate_negotiation,
)
from backend.protocols.mcp_client import MCPClientManager
from backend.protocols.mcp_server import create_mcp_asgi_app, mcp_lifespan


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LocalUvicornServer:
    """Runs an ASGI/FastAPI app on a free local ephemeral port in a daemon thread."""

    def __init__(self, app: FastAPI) -> None:
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "_LocalUvicornServer":
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Uvicorn test server failed to start on port {self.port}")
            time.sleep(0.02)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


class TestProtocolModuleDecoupling(unittest.TestCase):
    def test_no_top_level_wave2_imports_in_protocols(self) -> None:
        forbidden = {
            "backend.calendars.manager",
            "backend.agent.solver",
            "backend.agent.memory",
            "backend.agent.guardrails",
            "backend.agent.tracer",
        }
        proto_dir = Path(__file__).resolve().parents[1] / "backend" / "protocols"
        for py_file in proto_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(
                            alias.name,
                            forbidden,
                            f"{py_file.name} has top-level import {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for mod in forbidden:
                        self.assertFalse(
                            node.module == mod or node.module.startswith(mod + "."),
                            f"{py_file.name} has top-level from-import {node.module}",
                        )


class TestMCPServerAndClient(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_db = get_db_file()
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmpdir.name) / "test_protocols_mcp.db"
        configure_database(cls._db_path)

    @classmethod
    def tearDownClass(cls) -> None:
        configure_database(cls._orig_db)
        cls._tmpdir.cleanup()

    async def asyncSetUp(self) -> None:
        await repo.init_db()
        await config_manager.initialize()
        await config_manager.update_configs(
            {
                "mcp_bearer_token": "chrono-mcp-secret-token",
                "admin_password": "",
            }
        )

    async def test_mcp_streamable_http_auth_and_all_5_tools(self) -> None:
        from backend.agent.memory import memory_manager

        now = datetime.now().replace(second=0, microsecond=0)
        day_start = (now + timedelta(days=1)).replace(hour=9, minute=0)
        sched_task = await repo.create_task(
            {
                "task_type": "schedule",
                "title": "MCP 架构评审",
                "start_time": day_start + timedelta(hours=1),  # 10:00-11:00
                "end_time": day_start + timedelta(hours=2),
                "status": "pending",
            }
        )
        ddl_task = await repo.create_task(
            {
                "task_type": "memo_ddl",
                "title": "提交项目终版文档",
                "deadline": now + timedelta(hours=24),
                "status": "pending",
            }
        )
        self.assertIsNotNone(sched_task.id)
        self.assertIsNotNone(ddl_task.id)
        await memory_manager.add_memory(
            sender_id="default",
            memory_type=MemoryType.SEMANTIC.value,
            content="用户偏好在上午 09:00-11:00 处理高专注度深度工作",
            category="focus_preference",
            key="mcp_test_focus_pref",
            confidence=0.9,
        )

        @asynccontextmanager
        async def _lifespan(_app: FastAPI):
            async with mcp_lifespan():
                yield

        app = FastAPI(lifespan=_lifespan)
        app.mount("/mcp", create_mcp_asgi_app())

        with _LocalUvicornServer(app) as srv:
            mcp_url = f"{srv.base_url}/mcp"

            # 1) Missing and wrong Bearer token -> 401 (both /mcp/ directly and /mcp with redirect follow)
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as http_client:
                resp_missing = await http_client.post(
                    f"{mcp_url}/",
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                )
                self.assertEqual(resp_missing.status_code, 401)

                resp_missing_redirect = await http_client.post(
                    mcp_url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                )
                self.assertEqual(resp_missing_redirect.status_code, 401)

                resp_wrong = await http_client.post(
                    f"{mcp_url}/",
                    headers={"Authorization": "Bearer wrong-token"},
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                )
                self.assertEqual(resp_wrong.status_code, 401)

            # 2) Valid Bearer token -> MCP Streamable HTTP session + all 5 tools
            auth_headers = {"Authorization": "Bearer chrono-mcp-secret-token"}
            async with httpx.AsyncClient(headers=auth_headers, timeout=20.0) as authed_http:
                async with streamable_http_client(mcp_url, http_client=authed_http) as (
                    read_stream,
                    write_stream,
                    _,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tools_resp = await session.list_tools()
                        tool_names = {t.name for t in tools_resp.tools}
                        self.assertEqual(
                            tool_names,
                            {
                                "list_schedule_window",
                                "check_freebusy",
                                "plan_and_solve_schedule",
                                "query_deadlines",
                                "recall_user_preferences",
                            },
                        )

                        win_start_iso = day_start.isoformat()
                        win_end_iso = (day_start + timedelta(hours=9)).isoformat()

                        def _as_list(call_res) -> list[dict]:
                            sc = getattr(call_res, "structuredContent", None)
                            if isinstance(sc, dict) and isinstance(sc.get("result"), list):
                                return sc["result"]
                            return [json.loads(c.text) for c in (call_res.content or [])]

                        # Tool 1: list_schedule_window
                        res_list = await session.call_tool(
                            "list_schedule_window",
                            {"start_iso": win_start_iso, "end_iso": win_end_iso},
                        )
                        self.assertFalse(res_list.isError)
                        list_payload = _as_list(res_list)
                        self.assertTrue(any(ev.get("title") == "MCP 架构评审" for ev in list_payload))

                        # Tool 2: check_freebusy
                        res_fb = await session.call_tool(
                            "check_freebusy",
                            {"start_iso": win_start_iso, "end_iso": win_end_iso},
                        )
                        self.assertFalse(res_fb.isError)
                        fb_payload = _as_list(res_fb)
                        self.assertTrue(any("MCP 架构评审" in (s.get("title") or "") for s in fb_payload))

                        # Tool 3: plan_and_solve_schedule (avoids 10:00-11:00 busy slot)
                        tasks_payload = json.dumps(
                            [
                                {
                                    "block_id": "new_task_1",
                                    "title": "撰写 MCP 测试报告",
                                    "duration_minutes": 60,
                                    "priority": 8,
                                    "focus_level": 3,
                                }
                            ],
                            ensure_ascii=False,
                        )
                        res_solve = await session.call_tool(
                            "plan_and_solve_schedule",
                            {
                                "tasks_json": tasks_payload,
                                "window_start_iso": win_start_iso,
                                "window_end_iso": win_end_iso,
                            },
                        )
                        self.assertFalse(res_solve.isError)
                        solve_payload = json.loads(res_solve.content[0].text)
                        self.assertIn(solve_payload["status"], ("OPTIMAL", "FEASIBLE"))
                        self.assertEqual(len(solve_payload["placements"]), 1)
                        placed = solve_payload["placements"][0]
                        p_start = datetime.fromisoformat(placed["start_time"])
                        p_end = datetime.fromisoformat(placed["end_time"])
                        busy_start = day_start + timedelta(hours=1)
                        busy_end = day_start + timedelta(hours=2)
                        self.assertFalse(
                            p_start < busy_end and busy_start < p_end,
                            "Solver placement overlapped busy slot",
                        )

                        # Tool 4: query_deadlines
                        res_ddl = await session.call_tool("query_deadlines", {"within_hours": 48})
                        self.assertFalse(res_ddl.isError)
                        ddl_payload = _as_list(res_ddl)
                        self.assertTrue(any(d.get("title") == "提交项目终版文档" for d in ddl_payload))

                        # Tool 5: recall_user_preferences
                        res_mem = await session.call_tool(
                            "recall_user_preferences",
                            {"query": "上午 深度工作 专注", "top_k": 5},
                        )
                        self.assertFalse(res_mem.isError)
                        mem_payload = _as_list(res_mem)
                        self.assertTrue(
                            any("深度工作" in (m.get("content") or "") for m in mem_payload)
                        )

            # 3) Also test MCPClientManager connecting via streamable_http to /mcp
            client_mgr = MCPClientManager()
            try:
                discovered = await client_mgr.connect_server(
                    {
                        "name": "self_mcp",
                        "transport": "streamable_http",
                        "url": mcp_url,
                        "headers": auth_headers,
                        "tier": "read_only",
                    }
                )
                self.assertEqual(len(discovered), 5)
                http_call = await client_mgr.call_tool(
                    "self_mcp",
                    "query_deadlines",
                    {"within_hours": 48},
                )
                self.assertTrue(http_call["ok"])
            finally:
                await client_mgr.close()

    async def test_mcp_client_connects_example_stdio_server_and_enforces_guardrails(self) -> None:
        from backend.agent.guardrails import guardrail_policy
        from backend.agent.tracer import agent_tracer

        mgr = MCPClientManager()
        try:
            tools_meta = await mgr.connect_server(
                {
                    "name": "example_tools",
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["-m", "backend.protocols.example_mcp_server"],
                    "tier": "read_only",
                }
            )
            discovered_names = {t["name"] for t in tools_meta}
            self.assertEqual(
                discovered_names,
                {"estimate_commute_minutes", "get_weather_advisory"},
            )
            for item in mgr.list_tool_metadata():
                self.assertEqual(item["tier"], ToolTier.READ_ONLY.value)

            lc_tools = {t.name: t for t in mgr.get_langchain_tools()}
            self.assertIn("estimate_commute_minutes", lc_tools)
            self.assertIn("get_weather_advisory", lc_tools)

            # Invoke LangGraph StructuredTool directly
            commute_raw = await lc_tools["estimate_commute_minutes"].ainvoke(
                {"origin": "中关村", "destination": "国贸", "mode": "transit"}
            )
            commute_data = json.loads(commute_raw)
            self.assertTrue(commute_data["ok"])
            self.assertGreater(commute_data["result"]["minutes"], 0)

            weather_raw = await lc_tools["get_weather_advisory"].ainvoke(
                {"city": "Beijing", "date_iso": "2026-12-10"}
            )
            weather_data = json.loads(weather_raw)
            self.assertTrue(weather_data["ok"])
            self.assertEqual(weather_data["result"]["city"], "Beijing")

            # Guardrail check: READ_ONLY works in untrusted_context, recorded in tracer
            ctx = agent_tracer.start_trace(channel="web", sender_id="u1", user_input="test", path="slow")
            ok_call = await mgr.call_tool(
                "example_tools",
                "estimate_commute_minutes",
                {"origin": "A", "destination": "B"},
                untrusted_context=True,
                trace_ctx=ctx,
            )
            self.assertTrue(ok_call["ok"])
            self.assertEqual(len(ctx.tool_calls), 1)
            self.assertTrue(ctx.tool_calls[0]["allowed"])

            # Override a tool tier temporarily to test untrusted write blocking & HITL gate
            orig_tier = guardrail_policy.get_tool_tier("get_weather_advisory")
            try:
                guardrail_policy.register_tool_tier("get_weather_advisory", ToolTier.SAFE_WRITE)
                blocked_untrusted = await mgr.call_tool(
                    "example_tools",
                    "get_weather_advisory",
                    {"city": "Shanghai", "date_iso": "2026-12-10"},
                    untrusted_context=True,
                    trace_ctx=ctx,
                )
                self.assertFalse(blocked_untrusted["ok"])
                self.assertTrue(blocked_untrusted["blocked"])
                self.assertEqual(blocked_untrusted["reason"], "untrusted_data_write_forbidden")

                guardrail_policy.register_tool_tier(
                    "get_weather_advisory", ToolTier.DESTRUCTIVE_OR_EXTERNAL
                )
                needs_hitl = await mgr.call_tool(
                    "example_tools",
                    "get_weather_advisory",
                    {"city": "Shanghai", "date_iso": "2026-12-10"},
                    hitl_approved=False,
                    trace_ctx=ctx,
                )
                self.assertFalse(needs_hitl["ok"])
                self.assertTrue(needs_hitl["requires_hitl"])
                self.assertEqual(needs_hitl["reason"], "hitl_approval_required")
            finally:
                guardrail_policy.register_tool_tier("get_weather_advisory", orig_tier)
        finally:
            await mgr.close()


class TestA2ABlindNegotiatorE2E(unittest.IsolatedAsyncioTestCase):
    async def test_dual_port_blind_negotiation_converges_with_zero_title_leakage(self) -> None:
        base_day = (datetime.now() + timedelta(days=2)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        window_start = base_day + timedelta(hours=9)
        window_end = base_day + timedelta(hours=18)

        alice_secret_titles = ["秘密心理咨询", "核心并购保密会议"]
        bob_secret_titles = ["机密薪酬评审", "私人就诊安排"]

        # Alice is busy 09:00-14:00 and 16:00-18:00 -> free 14:00-16:00
        alice_busy = [
            CalendarBusySlot(
                provider="local",
                uid="alice-1",
                title=alice_secret_titles[0],
                start_time=base_day + timedelta(hours=9),
                end_time=base_day + timedelta(hours=12),
                movable=False,
            ),
            CalendarBusySlot(
                provider="local",
                uid="alice-2",
                title=alice_secret_titles[1],
                start_time=base_day + timedelta(hours=12),
                end_time=base_day + timedelta(hours=14),
                movable=False,
            ),
            CalendarBusySlot(
                provider="local",
                uid="alice-3",
                title="内部战略复盘",
                start_time=base_day + timedelta(hours=16),
                end_time=base_day + timedelta(hours=18),
                movable=False,
            ),
        ]

        # Bob is busy 09:00-15:00 and 17:00-18:00 -> free 15:00-17:00
        # Mutual free slot is 15:00-16:00!
        bob_busy = [
            CalendarBusySlot(
                provider="local",
                uid="bob-1",
                title=bob_secret_titles[0],
                start_time=base_day + timedelta(hours=9),
                end_time=base_day + timedelta(hours=15),
                movable=False,
            ),
            CalendarBusySlot(
                provider="local",
                uid="bob-2",
                title=bob_secret_titles[1],
                start_time=base_day + timedelta(hours=17),
                end_time=base_day + timedelta(hours=18),
                movable=False,
            ),
        ]

        captured_wire_payloads: list[str] = []

        async def _alice_fb(_s: datetime, _e: datetime) -> list[CalendarBusySlot]:
            return list(alice_busy)

        async def _bob_fb(_s: datetime, _e: datetime) -> list[CalendarBusySlot]:
            return list(bob_busy)

        svc_a = A2ANegotiatorService(
            freebusy_provider=_alice_fb,
            agent_name="Alice Chrono",
        )
        svc_b = A2ANegotiatorService(
            freebusy_provider=_bob_fb,
            agent_name="Bob Chrono",
        )

        app_a = FastAPI()
        app_a.include_router(create_a2a_router(svc_a))
        app_b = FastAPI()
        app_b.include_router(create_a2a_router(svc_b))

        @app_b.middleware("http")
        async def _capture_traffic(request, call_next):
            raw_req = (await request.body()).decode("utf-8", errors="ignore")
            if raw_req:
                captured_wire_payloads.append(raw_req)
            resp = await call_next(request)
            return resp

        with _LocalUvicornServer(app_a) as srv_a, _LocalUvicornServer(app_b) as srv_b:
            self.assertNotEqual(srv_a.port, srv_b.port)

            async with httpx.AsyncClient(timeout=10.0) as client:
                card_a = (await client.get(f"{srv_a.base_url}/.well-known/agent.json")).json()
                card_b = (await client.get(f"{srv_b.base_url}/.well-known/agent.json")).json()
                self.assertEqual(card_a["name"], "Alice Chrono")
                self.assertEqual(card_b["name"], "Bob Chrono")
                self.assertTrue(card_b["capabilities"]["blindNegotiation"])

                # Alice initiates blind negotiation with Bob on separate ephemeral port
                outcome = await initiate_negotiation(
                    peer_url=srv_b.base_url,
                    duration_minutes=60,
                    window_start=window_start,
                    window_end=window_end,
                    max_rounds=3,
                    local_busy_slots=alice_busy,
                    forbidden_titles=alice_secret_titles + bob_secret_titles + ["内部战略复盘"],
                    http_client=client,
                )

                self.assertTrue(outcome["ok"])
                self.assertEqual(outcome["status"], "completed")
                self.assertLessEqual(outcome["rounds_used"], 3)
                agreed = outcome["agreed_slot"]
                self.assertIsNotNone(agreed)

                ag_start = datetime.fromisoformat(agreed["start_time"])
                ag_end = datetime.fromisoformat(agreed["end_time"])
                self.assertEqual(ag_start, base_day + timedelta(hours=15))
                self.assertEqual(ag_end, base_day + timedelta(hours=16))

                # Assert zero privacy leakage across every captured wire payload & final result
                self.assertTrue(len(captured_wire_payloads) >= 1)
                combined_wire = "\n".join(captured_wire_payloads) + "\n" + json.dumps(
                    outcome, ensure_ascii=False
                )
                for secret in alice_secret_titles + bob_secret_titles + ["内部战略复盘"]:
                    self.assertNotIn(secret, combined_wire)
                for forbidden_key in ('"title"', '"description"', '"task_id"', '"uid"'):
                    self.assertNotIn(forbidden_key, "\n".join(captured_wire_payloads))

                # Verify tasks/get and tasks/cancel JSON-RPC state transitions
                session_id = outcome["session_id"]
                get_resp = await client.post(
                    f"{srv_b.base_url}/a2a/rpc",
                    json={
                        "jsonrpc": "2.0",
                        "id": "get-1",
                        "method": "tasks/get",
                        "params": {"id": session_id},
                    },
                )
                self.assertEqual(get_resp.status_code, 200)
                self.assertEqual(get_resp.json()["result"]["status"]["state"], "completed")

                cancel_resp = await client.post(
                    f"{srv_b.base_url}/a2a/rpc",
                    json={
                        "jsonrpc": "2.0",
                        "id": "cancel-1",
                        "method": "tasks/cancel",
                        "params": {"id": session_id},
                    },
                )
                self.assertEqual(cancel_resp.status_code, 200)
                self.assertEqual(cancel_resp.json()["result"]["status"]["state"], "canceled")

    async def test_bounded_rounds_disjoint_and_privacy_sanitizer_guard(self) -> None:
        base_day = (datetime.now() + timedelta(days=3)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        window_start = base_day + timedelta(hours=9)
        window_end = base_day + timedelta(hours=12)

        # Peer A busy entire 09:00-12:00 (fixed), Peer B free -> still disjoint -> input-required after 3 rounds
        alice_busy = [
            CalendarBusySlot(
                provider="local",
                uid="a-full",
                title="保密全天闭门会",
                start_time=window_start,
                end_time=window_end,
                movable=False,
            )
        ]

        async def _bob_fb(_s: datetime, _e: datetime) -> list[CalendarBusySlot]:
            return [
                CalendarBusySlot(
                    provider="local",
                    uid="b-full",
                    title="保密高管会",
                    start_time=window_start,
                    end_time=window_end,
                    movable=False,
                )
            ]

        svc_b = A2ANegotiatorService(freebusy_provider=_bob_fb)
        app_b = FastAPI()
        app_b.include_router(create_a2a_router(svc_b))

        with _LocalUvicornServer(app_b) as srv_b:
            outcome = await initiate_negotiation(
                peer_url=srv_b.base_url,
                duration_minutes=60,
                window_start=window_start,
                window_end=window_end,
                max_rounds=3,
                local_busy_slots=alice_busy,
                forbidden_titles=["保密全天闭门会", "保密高管会"],
            )
            self.assertFalse(outcome["ok"])
            self.assertEqual(outcome["status"], "input-required")
            self.assertEqual(outcome["rounds_used"], 3)
            self.assertIn("fallback_card", outcome)
            self.assertEqual(outcome["fallback_card"]["card_type"], "human_fallback")

        # Privacy sanitizer must catch forbidden keys and sensitive titles
        with self.assertRaises(PrivacyLeakageError):
            assert_zero_privacy_leakage({"offers": [{"slot_id": "1", "title": "秘密会议"}]})
        with self.assertRaises(PrivacyLeakageError):
            assert_zero_privacy_leakage({"task_id": 42})
        with self.assertRaises(PrivacyLeakageError):
            assert_zero_privacy_leakage(
                {"note": "包含敏感词：秘密心理咨询"},
                forbidden_titles=["秘密心理咨询"],
            )

        card = generate_human_fallback_card(
            duration_minutes=60,
            window_start=window_start,
            window_end=window_end,
            candidate_slots=[],
        )
        assert_zero_privacy_leakage(card, forbidden_titles=["秘密心理咨询"])

    async def test_session_lru_bound_and_midnight_sleep_hour_zero(self) -> None:
        from unittest.mock import patch
        from backend.protocols.a2a_negotiator import _get_sleep_hours

        with patch.object(config_manager, "get", side_effect=lambda k, d=None: 0 if "sleep" in k else d):
            self.assertEqual(_get_sleep_hours(), (0, 0))

        async def _empty_fb(_s: datetime, _e: datetime) -> list[CalendarBusySlot]:
            return []

        svc = A2ANegotiatorService(freebusy_provider=_empty_fb, max_sessions=2)
        base = datetime(2026, 12, 10, 9, 0)
        for sid in ("s1", "s2", "s3"):
            code, _ = await svc.handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": sid,
                    "method": "tasks/send",
                    "params": {
                        "id": sid,
                        "window_start": base.isoformat(),
                        "window_end": (base + timedelta(hours=3)).isoformat(),
                        "duration_minutes": 60,
                    },
                }
            )
            self.assertEqual(code, 200)
        self.assertEqual(list(svc._sessions.keys()), ["s2", "s3"])


if __name__ == "__main__":
    unittest.main()
