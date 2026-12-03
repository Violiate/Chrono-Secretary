"""Built-in standalone stdio MCP server exposing commute & weather advisory tools.

Runnable via:
    python -m backend.protocols.example_mcp_server
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import logging
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

# Ensure logs never pollute stdout (which carries the MCP stdio JSON-RPC stream).
logging.basicConfig(
    level=logging.WARNING,
    stream=sys.stderr,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

example_mcp = FastMCP("chrono-example-tools")

_MODE_BASE_MINUTES: dict[str, int] = {
    "transit": 32,
    "subway": 28,
    "bus": 38,
    "driving": 22,
    "car": 22,
    "taxi": 22,
    "cycling": 25,
    "bike": 25,
    "walking": 45,
    "walk": 45,
}

_MODE_BUFFER_MINUTES: dict[str, int] = {
    "transit": 10,
    "subway": 8,
    "bus": 12,
    "driving": 10,
    "car": 10,
    "taxi": 8,
    "cycling": 5,
    "bike": 5,
    "walking": 5,
    "walk": 5,
}


def _stable_offset(seed_text: str, span: int) -> int:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "big") % max(1, span)


@example_mcp.tool()
async def estimate_commute_minutes(
    origin: str,
    destination: str,
    mode: str = "transit",
) -> dict[str, Any]:
    """Estimate travel time and recommended buffer between two locations.

    Args:
        origin: Departure location name or address.
        destination: Arrival location name or address.
        mode: Transport mode ('transit', 'driving', 'cycling', or 'walking').
    """
    src = (origin or "").strip() or "当前位置"
    dst = (destination or "").strip() or "目的地"
    norm_mode = (mode or "transit").strip().lower()
    if norm_mode not in _MODE_BASE_MINUTES:
        norm_mode = "transit"

    if src.lower() == dst.lower():
        travel_minutes = 5
        buffer_minutes = 5
    else:
        base = _MODE_BASE_MINUTES[norm_mode]
        delta = _stable_offset(f"{src.lower()}->{dst.lower()}:{norm_mode}", 19)
        travel_minutes = base + delta
        buffer_minutes = _MODE_BUFFER_MINUTES[norm_mode]

    total_recommended = travel_minutes + buffer_minutes
    return {
        "origin": src,
        "destination": dst,
        "mode": norm_mode,
        "minutes": travel_minutes,
        "buffer_minutes": buffer_minutes,
        "total_recommended_minutes": total_recommended,
        "advisory": (
            f"从「{src}」前往「{dst}」({norm_mode}) 预计耗时约 {travel_minutes} 分钟，"
            f"建议预留 {buffer_minutes} 分钟缓冲（总计 {total_recommended} 分钟）。"
        ),
    }


@example_mcp.tool()
async def get_weather_advisory(city: str, date_iso: str) -> dict[str, Any]:
    """Get weather forecast summary and outdoor/commute scheduling advisory.

    Args:
        city: City name (e.g. 'Beijing', 'Shanghai', '深圳').
        date_iso: Target date in ISO format (e.g. '2026-12-05' or full ISO timestamp).
    """
    city_name = (city or "").strip() or "Shanghai"
    date_text = (date_iso or "").strip() or datetime.now().date().isoformat()
    date_part = date_text[:10]

    bucket = _stable_offset(f"{city_name.lower()}:{date_part}", 10)
    if bucket <= 4:
        condition = "clear"
        rain_prob = 0.1
        multiplier = 1.0
        temp_c = 18 + (bucket % 6)
        advisory = f"{city_name} ({date_part}) 天气晴好，适合户外活动与常规通勤。"
    elif bucket <= 7:
        condition = "cloudy"
        rain_prob = 0.25
        multiplier = 1.05
        temp_c = 15 + (bucket % 5)
        advisory = f"{city_name} ({date_part}) 多云微风，通勤路况总体平稳。"
    elif bucket == 8:
        condition = "light_rain"
        rain_prob = 0.65
        multiplier = 1.2
        temp_c = 13
        advisory = f"{city_name} ({date_part}) 预计有小雨，建议携带雨具并提前 10-15 分钟出发。"
    else:
        condition = "heavy_rain"
        rain_prob = 0.9
        multiplier = 1.35
        temp_c = 11
        advisory = f"{city_name} ({date_part}) 可能有强降雨，户外日程建议调整或预留充足通勤余量。"

    return {
        "city": city_name,
        "date_iso": date_part,
        "condition": condition,
        "temperature_c": temp_c,
        "rain_probability": rain_prob,
        "commute_multiplier": multiplier,
        "advisory": advisory,
    }


def main() -> None:
    example_mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
