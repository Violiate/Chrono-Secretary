"""Bidirectional MCP and privacy-preserving A2A protocol modules."""
from __future__ import annotations

from backend.protocols.a2a_negotiator import (
    A2ANegotiatorService,
    NegotiationSession,
    PrivacyLeakageError,
    a2a_router,
    assert_zero_privacy_leakage,
    create_a2a_router,
    generate_human_fallback_card,
    initiate_negotiation,
)
from backend.protocols.mcp_client import MCPClientManager, mcp_client_manager
from backend.protocols.mcp_server import (
    create_mcp_asgi_app,
    mcp_lifespan,
    mcp_server,
)

__all__ = [
    "A2ANegotiatorService",
    "MCPClientManager",
    "NegotiationSession",
    "PrivacyLeakageError",
    "a2a_router",
    "assert_zero_privacy_leakage",
    "create_a2a_router",
    "create_mcp_asgi_app",
    "generate_human_fallback_card",
    "initiate_negotiation",
    "mcp_client_manager",
    "mcp_lifespan",
    "mcp_server",
]
