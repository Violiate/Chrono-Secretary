"""Milestone M7 tests: API routes, non-monkey-patched chat_simulate, main app mounts & Web UI tabs."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
import httpx

from backend.agent.memory import memory_manager
from backend.agent.tracer import agent_tracer
from backend.api import routes as routes_module
from backend.channels.manager import channel_manager
from backend.core.config_manager import config_manager
from backend.core.database import configure_database, get_db_file
from backend.core.orchestrator import orchestrator
from backend.core.repository import repo
from backend.core.schemas import ChannelType, LLMCallMetrics, MemoryType, TaskEventType, ToolTier
from backend.protocols.mcp_client import mcp_client_manager


def _build_routes_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(routes_module.router)
    return app


def _load_main_module():
    """Import backend.main cleanly; if parallel M6 graph.py is still finishing, stub only for route inspection."""
    if importlib.util.find_spec("backend.agent.graph") is not None:
        if "backend.main" in sys.modules:
            return importlib.reload(sys.modules["backend.main"])
        return importlib.import_module("backend.main")

    stub_graph = types.ModuleType("backend.agent.graph")

    async def _noop() -> None:
        return None

    stub_graph.init_checkpointer = _noop  # type: ignore[attr-defined]
    stub_graph.close_checkpointer = _noop  # type: ignore[attr-defined]
    inserted = False
    if "backend.agent.graph" not in sys.modules:
        sys.modules["backend.agent.graph"] = stub_graph
        inserted = True
    try:
        if "backend.main" in sys.modules:
            return importlib.reload(sys.modules["backend.main"])
        return importlib.import_module("backend.main")
    finally:
        if inserted:
            sys.modules.pop("backend.agent.graph", None)


class TestAgentRoutesAndUI(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_db = get_db_file()
        cls._orig_ckpt_env = os.environ.get("CHRONO_CHECKPOINT_DB_PATH")
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmpdir.name) / "test_api_agent_ui.db"
        cls._ckpt_path = Path(cls._tmpdir.name) / "test_checkpoints.db"
        configure_database(cls._db_path)
        os.environ["CHRONO_CHECKPOINT_DB_PATH"] = str(cls._ckpt_path)

    @classmethod
    def tearDownClass(cls) -> None:
        configure_database(cls._orig_db)
        if cls._orig_ckpt_env is None:
            os.environ.pop("CHRONO_CHECKPOINT_DB_PATH", None)
        else:
            os.environ["CHRONO_CHECKPOINT_DB_PATH"] = cls._orig_ckpt_env
        cls._tmpdir.cleanup()

    async def asyncSetUp(self) -> None:
        self.assertEqual(get_db_file(), self._db_path)
        self.assertNotEqual(get_db_file().name, "chrono.db")
        await repo.init_db()
        await config_manager.initialize()
        await config_manager.update_configs(
            {
                "admin_password": "",
                "mcp_bearer_token": "",
                "embedding_api_key": "",
                "embedding_model": "",
            }
        )

    async def test_secret_config_keys_mask_mcp_and_embedding_keys(self) -> None:
        self.assertIn("mcp_bearer_token", routes_module.SECRET_CONFIG_KEYS)
        self.assertIn("embedding_api_key", routes_module.SECRET_CONFIG_KEYS)

        app = _build_routes_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            put_resp = await client.put(
                "/api/config",
                json={
                    "config": {
                        "mcp_bearer_token": "mcp-secret-token-9876",
                        "embedding_api_key": "emb-secret-key-1234",
                    }
                },
            )
            self.assertEqual(put_resp.status_code, 200)
            put_data = put_resp.json()
            self.assertIn(routes_module.MASK_TOKEN, put_data["config"]["mcp_bearer_token"])
            self.assertIn(routes_module.MASK_TOKEN, put_data["config"]["embedding_api_key"])
            self.assertNotIn("mcp-secret-token-9876", put_data["config"]["mcp_bearer_token"])
            self.assertNotIn("emb-secret-key-1234", put_data["config"]["embedding_api_key"])
            self.assertTrue(put_data["secret_configured"]["mcp_bearer_token"])
            self.assertTrue(put_data["secret_configured"]["embedding_api_key"])

            get_resp = await client.get("/api/config")
            self.assertEqual(get_resp.status_code, 200)
            masked_mcp = get_resp.json()["config"]["mcp_bearer_token"]
            masked_emb = get_resp.json()["config"]["embedding_api_key"]
            self.assertIn(routes_module.MASK_TOKEN, masked_mcp)
            self.assertIn(routes_module.MASK_TOKEN, masked_emb)

            # Resubmitting masked tokens must NOT overwrite stored secrets
            resave = await client.put(
                "/api/config",
                json={"config": {"mcp_bearer_token": masked_mcp, "embedding_api_key": masked_emb}},
            )
            self.assertEqual(resave.status_code, 200)
            self.assertEqual(config_manager.get("mcp_bearer_token"), "mcp-secret-token-9876")
            self.assertEqual(config_manager.get("embedding_api_key"), "emb-secret-key-1234")

    async def test_chat_simulate_uses_reply_sink_without_monkeypatching_and_resolves_hitl(self) -> None:
        self.assertFalse(
            hasattr(routes_module, "_simulate_lock"),
            "routes.py must remove global _simulate_lock",
        )

        app = _build_routes_test_app()
        transport = httpx.ASGITransport(app=app)

        sentinel_calls = 0

        async def _sentinel_send(channel, recipient_id, text, context_token=None):
            nonlocal sentinel_calls
            sentinel_calls += 1
            return "real-send"

        orig_send = channel_manager.send_message
        channel_manager.send_message = _sentinel_send  # type: ignore[method-assign]
        try:
            sig = inspect.signature(orchestrator.handle_message)
            has_reply_sink = "reply_sink" in sig.parameters

            observed_sinks: list[object] = []

            async def _fake_handle_message(msg, reply_sink=None):
                # Assert channel_manager.send_message was NEVER mutated by chat_simulate
                self.assertIs(channel_manager.send_message, _sentinel_send)
                self.assertIsNotNone(reply_sink)
                observed_sinks.append(reply_sink)
                sent_id = await reply_sink(
                    msg.channel,
                    msg.sender_id,
                    f"草稿已生成: {msg.text}",
                    context_token=msg.context_token,
                )
                await repo.upsert_hitl_binding(
                    thread_id=f"thread-{msg.message_id}",
                    channel=msg.channel.value,
                    sender_id=msg.sender_id,
                    platform_msg_id=str(sent_id),
                    draft_summary=msg.text,
                    status="waiting",
                )
                return f"草稿已生成: {msg.text}"

            if has_reply_sink:
                orig_handle = orchestrator.handle_message

                async def _spy_handle(msg, reply_sink=None):
                    self.assertIs(channel_manager.send_message, _sentinel_send)
                    self.assertIsNotNone(reply_sink)
                    observed_sinks.append(reply_sink)
                    return await orig_handle(msg, reply_sink=reply_sink)

                with patch.object(orchestrator, "handle_message", side_effect=_spy_handle):
                    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                        r1, r2 = await asyncio.gather(
                            client.post("/api/chat/simulate", json={"text": "30分钟后提醒我喝水"}),
                            client.post("/api/chat/simulate", json={"text": "我还有什么事没做"}),
                        )
            else:
                with (
                    patch.object(orchestrator, "handle_message", side_effect=_fake_handle_message),
                    patch.object(
                        orchestrator,
                        "get_last_trace_id",
                        return_value="trace-mock-123",
                        create=True,
                    ),
                ):
                    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                        r1, r2 = await asyncio.gather(
                            client.post("/api/chat/simulate", json={"text": "帮我排一下明天的报告"}),
                            client.post("/api/chat/simulate", json={"text": "周四晚上别排"}),
                        )

            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(sentinel_calls, 0)
            self.assertEqual(len(observed_sinks), 2)
            self.assertIsNot(observed_sinks[0], observed_sinks[1])
            self.assertIn("trace_id", r1.json())
            self.assertIn("trace_id", r2.json())

            # Explicitly verify HITL draft binding resolves message_id for Quote Reply
            with (
                patch.object(orchestrator, "handle_message", side_effect=_fake_handle_message),
                patch.object(
                    orchestrator,
                    "get_last_trace_id",
                    return_value="trace-hitl-001",
                    create=True,
                ),
            ):
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    hitl_resp = await client.post(
                        "/api/chat/simulate",
                        json={"text": "请帮我安排三份实验报告"},
                    )
            self.assertEqual(hitl_resp.status_code, 200)
            hitl_data = hitl_resp.json()
            self.assertTrue(hitl_data["ok"])
            self.assertIsNotNone(hitl_data["message_id"])
            self.assertEqual(hitl_data["trace_id"], "trace-hitl-001")
            self.assertEqual(hitl_data["intercepted"], 1)
        finally:
            channel_manager.send_message = orig_send  # type: ignore[method-assign]

    async def test_agent_traces_endpoints(self) -> None:
        fast_ctx = agent_tracer.start_trace(
            channel="web",
            sender_id="u_trace",
            user_input="明天9点开会",
            path="fast",
        )
        agent_tracer.record_node(fast_ctx, "router", 2.1, {"path": "fast"})
        await agent_tracer.finish_trace(fast_ctx, status="completed")

        slow_ctx = agent_tracer.start_trace(
            channel=ChannelType.TELEGRAM,
            sender_id="web-simulator",
            user_input="帮我排程两份报告",
            path="slow",
            thread_id="thread-xyz",
        )
        agent_tracer.record_node(slow_ctx, "decompose_and_solve", 19.4, {"tasks": 2})
        agent_tracer.record_tool_call(
            slow_ctx,
            tool="check_freebusy",
            tier=ToolTier.READ_ONLY,
            args_summary={"window": "2d"},
            result_summary={"busy": 1},
            allowed=True,
            latency_ms=4.5,
        )
        agent_tracer.record_guardrail_event(slow_ctx, "injection_scan", {"flags": []})
        agent_tracer.record_solver(slow_ctx, "OPTIMAL", 12.3)
        agent_tracer.record_llm_usage(
            slow_ctx,
            LLMCallMetrics(model="glm-4-flash", prompt_tokens=120, completion_tokens=45, total_tokens=165),
        )
        agent_tracer.set_snapshot(slow_ctx, {"calendar_snapshot_hash": "abc123"})
        await agent_tracer.finish_trace(slow_ctx, status="interrupted")

        app = _build_routes_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            all_resp = await client.get("/api/agent/traces?limit=20")
            self.assertEqual(all_resp.status_code, 200)
            all_data = all_resp.json()
            self.assertTrue(all_data["ok"])
            trace_ids = {t["trace_id"] for t in all_data["traces"]}
            self.assertIn(fast_ctx.trace_id, trace_ids)
            self.assertIn(slow_ctx.trace_id, trace_ids)

            slow_resp = await client.get("/api/agent/traces?path=slow&limit=10")
            self.assertEqual(slow_resp.status_code, 200)
            slow_traces = slow_resp.json()["traces"]
            self.assertTrue(all(t["path"] == "slow" for t in slow_traces))
            self.assertTrue(any(t["trace_id"] == slow_ctx.trace_id for t in slow_traces))

            detail_resp = await client.get(f"/api/agent/traces/{slow_ctx.trace_id}")
            self.assertEqual(detail_resp.status_code, 200)
            detail = detail_resp.json()["trace"]
            self.assertEqual(detail["solver_status"], "OPTIMAL")
            self.assertEqual(detail["total_tokens"], 165)
            self.assertEqual(detail["snapshot"]["calendar_snapshot_hash"], "abc123")
            self.assertEqual(len(detail["tool_calls"]), 1)

            missing_resp = await client.get("/api/agent/traces/nonexistent-trace")
            self.assertEqual(missing_resp.status_code, 404)

    async def test_agent_memories_crud_and_reflection(self) -> None:
        sem = await memory_manager.add_memory(
            "default",
            MemoryType.SEMANTIC,
            "实验报告通常需要比预期多 1.5 倍时间",
            category="experiment_report",
            key="test_sem_report_bias",
            confidence=0.85,
        )
        epi = await memory_manager.add_memory(
            "default",
            MemoryType.EPISODIC,
            "周三晚间用户曾主动推迟算法作业",
            category="homework",
            key="test_epi_defer",
            confidence=0.72,
        )

        now = datetime.now().replace(second=0, microsecond=0)
        await memory_manager.record_event(
            task_id=101,
            event_type=TaskEventType.COMPLETED,
            category="coding",
            sender_id="default",
            planned_minutes=60,
            actual_minutes=90,
            scheduled_hour=10,
            created_at=now - timedelta(minutes=10),
        )

        app = _build_routes_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            list_resp = await client.get("/api/agent/memories")
            self.assertEqual(list_resp.status_code, 200)
            ids = {m["id"] for m in list_resp.json()["memories"]}
            self.assertIn(sem.id, ids)
            self.assertIn(epi.id, ids)

            sem_resp = await client.get("/api/agent/memories?memory_type=semantic")
            self.assertEqual(sem_resp.status_code, 200)
            sem_items = sem_resp.json()["memories"]
            self.assertTrue(all(m["memory_type"] == "semantic" for m in sem_items))
            self.assertTrue(any(m["id"] == sem.id for m in sem_items))

            q_resp = await client.get("/api/agent/memories?q=实验报告&sender_id=default&memory_type=semantic")
            self.assertEqual(q_resp.status_code, 200)
            self.assertTrue(any(m["id"] == sem.id for m in q_resp.json()["memories"]))

            pin_resp = await client.patch(f"/api/agent/memories/{sem.id}", json={"pinned": True})
            self.assertEqual(pin_resp.status_code, 200)
            self.assertTrue(pin_resp.json()["memory"]["pinned"])

            unpin_resp = await client.patch(f"/api/agent/memories/{sem.id}", json={"pinned": False})
            self.assertEqual(unpin_resp.status_code, 200)
            self.assertFalse(unpin_resp.json()["memory"]["pinned"])

            reflect_resp = await client.post("/api/agent/memories/reflect", json={"sender_id": "default"})
            self.assertEqual(reflect_resp.status_code, 200)
            refl = reflect_resp.json()["reflection"]
            self.assertAlmostEqual(refl["bias_ratios"]["coding"], 1.5, places=2)

            del_resp = await client.delete(f"/api/agent/memories/{epi.id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertTrue(del_resp.json()["deleted"])

            del_again = await client.delete(f"/api/agent/memories/{epi.id}")
            self.assertEqual(del_again.status_code, 404)

    async def test_mcp_tools_outbox_flush_and_admin_auth(self) -> None:
        sample_tools = [
            {
                "server_name": "example_tools",
                "name": "estimate_commute_minutes",
                "qualified_name": "example_tools:estimate_commute_minutes",
                "description": "Estimate commute",
                "tier": "read_only",
                "transport": "stdio",
            }
        ]
        app = _build_routes_test_app()
        transport = httpx.ASGITransport(app=app)

        with patch.object(mcp_client_manager, "list_tool_metadata", return_value=sample_tools):
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tools_resp = await client.get("/api/agent/mcp/tools")
                self.assertEqual(tools_resp.status_code, 200)
                self.assertEqual(tools_resp.json()["total"], 1)
                self.assertEqual(tools_resp.json()["tools"][0]["name"], "estimate_commute_minutes")

                flush_resp = await client.post("/api/calendars/outbox/flush")
                self.assertEqual(flush_resp.status_code, 200)
                self.assertTrue(flush_resp.json()["ok"])
                self.assertIn("processed", flush_resp.json()["stats"])

                # Admin auth protection check
                await config_manager.update_configs({"admin_password": "top-secret-panel-pass"})
                try:
                    for method, url in (
                        ("GET", "/api/agent/traces"),
                        ("GET", "/api/agent/memories"),
                        ("GET", "/api/agent/mcp/tools"),
                        ("POST", "/api/calendars/outbox/flush"),
                    ):
                        unauth = await client.request(method, url)
                        self.assertEqual(unauth.status_code, 401, f"{method} {url} must require auth")
                        authed = await client.request(
                            method,
                            url,
                            headers={"X-Admin-Password": "top-secret-panel-pass"},
                        )
                        self.assertEqual(authed.status_code, 200, f"{method} {url} failed with valid auth")
                finally:
                    await config_manager.update_configs({"admin_password": ""})

    async def test_main_app_mounts_and_frontend_ui_tabs(self) -> None:
        main_mod = _load_main_module()
        app = main_mod.app

        route_paths = [getattr(r, "path", "") for r in app.routes]
        self.assertIn("/.well-known/agent.json", route_paths)
        self.assertIn("/a2a/rpc", route_paths)
        self.assertIn("/mcp", route_paths)
        static_mount_path = "" if "" in route_paths else "/"
        self.assertIn(static_mount_path, route_paths)
        self.assertLess(route_paths.index("/.well-known/agent.json"), route_paths.index(static_mount_path))
        self.assertLess(route_paths.index("/a2a/rpc"), route_paths.index(static_mount_path))
        self.assertLess(route_paths.index("/mcp"), route_paths.index(static_mount_path))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            html_resp = await client.get("/")
            self.assertEqual(html_resp.status_code, 200)
            html = html_resp.text
            self.assertIn("Agent Traces", html)
            self.assertIn("Memory 画像", html)
            self.assertIn("key: 'traces'", html)
            self.assertIn("key: 'memory'", html)
            self.assertIn("触发反思校准", html)
            self.assertIn("/api/agent/traces", html)
            self.assertIn("/api/agent/memories", html)
            for cls_name in (".panel", ".tag-pill", ".btn-dark", ".btn-outline", ".input-base"):
                self.assertIn(cls_name, html)

            card_resp = await client.get("/.well-known/agent.json")
            self.assertEqual(card_resp.status_code, 200)
            card = card_resp.json()
            self.assertIn("capabilities", card)
            self.assertTrue(card["capabilities"]["blindNegotiation"])

        # Verify lifespan initializes and shuts down cleanly without errors
        with (
            patch.object(main_mod.channel_manager, "start_all", new=AsyncMock()),
            patch.object(main_mod.channel_manager, "stop_all", new=AsyncMock()),
            patch.object(main_mod.scheduler_manager, "start", new=AsyncMock()),
            patch.object(main_mod.scheduler_manager, "stop", new=AsyncMock()),
            patch.object(main_mod.mcp_client_manager, "initialize", new=AsyncMock()) as init_mcp,
            patch.object(main_mod.mcp_client_manager, "close", new=AsyncMock()) as close_mcp,
            patch.object(main_mod.llm_client, "close", new=AsyncMock()) as close_llm,
        ):
            async with main_mod.lifespan(app):
                init_mcp.assert_awaited_once()
            close_mcp.assert_awaited_once()
            close_llm.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
