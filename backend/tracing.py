# backend/tracing.py

from datetime import datetime, timezone
from typing import Any, Literal, TypedDict
from uuid import uuid4


NodeStatus = Literal["success", "failed", "skipped"]


class NodeLog(TypedDict, total=False):
    node_name: str
    status: NodeStatus
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    elapsed_ms: float
    error: str


def create_trace_id(prefix: str = "trace") -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid4().hex[:8]
    return f"{prefix}_{timestamp}_{short_uuid}"


def build_node_log(
        node_name: str,
        status: NodeStatus,
        input_summary: dict[str, Any] | None = None,
        output_summary: dict[str, Any] | None = None,
        elapsed_ms: float = 0.0,
        error: str = "",
) -> NodeLog:
    return {
        "node_name": node_name,
        "status": status,
        "input_summary": input_summary or {},
        "output_summary": output_summary or {},
        "elapsed_ms": elapsed_ms,
        "error": error,
    }
