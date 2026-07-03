# backend/travel_state.py

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Any, Literal, TypedDict

from backend.config import get_plan_mode_config, normalize_planning_mode
from backend.tracing import NodeLog, create_trace_id


IntentType = Literal[
    "travel_planning",
    "travel_modify",
    "travel_qa",
    "budget_check",
    "food_recommend",
    "transport_suggest",
    "general_chat",
]

TaskType = Literal[
    "destination_rag",
    "attraction_recommend",
    "food_recommend",
    "transport_suggest",
    "budget_estimate",
    "generate_itinerary",
    "optimize_itinerary",
]

TaskStatus = Literal["pending", "running", "success", "failed", "skipped"]


class TaskItem(TypedDict, total=False):
    task_type: TaskType
    status: TaskStatus
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    error: str


class RawSource(TypedDict, total=False):
    source: str
    chunk_index: int
    content_preview: str
    score: float
    metadata: dict[str, Any]


class ReferenceSummary(TypedDict, total=False):
    title: str
    summary: str
    source_label: str
    uncertainty: str


class ToolCallTrace(TypedDict, total=False):
    tool_name: str
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    success: bool
    elapsed_ms: float
    error: str


class TravelAgentState(TypedDict, total=False):
    # 请求基础层
    message: str
    session_id: str
    trace_id: str

    # 产品配置层
    planning_mode: str
    retrieval_config: dict[str, Any]

    # 旅行事实层
    destination: str
    departure_city: str
    start_date: str
    end_date: str
    days: int | None
    travelers: int | None
    budget: float | None

    # 偏好约束层
    preferences: dict[str, Any]
    constraints: dict[str, Any]
    missing_fields: list[str]

    # 路由任务层
    primary_intent: IntentType
    secondary_intents: list[str]
    task_list: list[TaskItem]
    current_task_index: int

    # 工具结果层
    rag_context: str
    rag_query_focus: str
    rag_query_terms: list[str]
    rag_query_text: str
    rag_retrieval_mode: str
    rag_configured_retrieval_mode: str
    rag_hit_count: int
    rag_vector_error: str
    rag_index_status: dict[str, Any]
    candidate_attractions: list[dict[str, Any]]
    candidate_foods: list[dict[str, Any]]
    transport_result: dict[str, Any]
    budget_result: dict[str, Any]
    itinerary: dict[str, Any]

    # 人机干预层
    need_human_input: bool
    human_question: str
    human_options: list[str]
    human_feedback: str
    state_snapshot: dict[str, Any]

    # 展示结果层
    data: dict[str, Any]
    reference_summaries: list[ReferenceSummary]
    final_answer: str

    # 内部诊断层
    raw_sources: list[RawSource]
    tool_calls: list[ToolCallTrace]
    node_logs: list[NodeLog]
    error: str | None


SNAPSHOT_ALLOWED_KEYS = {
    # 会话与配置
    "message",
    "session_id",
    "trace_id",
    "planning_mode",
    "retrieval_config",

    # 核心旅行事实
    "destination",
    "departure_city",
    "start_date",
    "end_date",
    "days",
    "travelers",
    "budget",

    # 偏好与约束
    "preferences",
    "constraints",
    "missing_fields",

    # 意图和人机交互
    "primary_intent",
    "need_human_input",
    "human_question",
    "human_options",
    "human_feedback",

    # 已经生成的可复用业务结果
    "candidate_attractions",
    "candidate_foods",
    "transport_result",
    "budget_result",
    "itinerary",
    "reference_summaries",
}



EXTRA_INPUT_ALLOWED_KEYS = {
    "destination",
    "departure_city",
    "start_date",
    "end_date",
    "days",
    "travelers",
    "budget",
    "preferences",
    "constraints",
    "human_feedback",
}


def create_empty_state() -> TravelAgentState:
    return {
        "message": "",
        "session_id": "default_session",
        "trace_id": "",

        "planning_mode": "standard",
        "retrieval_config": get_plan_mode_config("standard"),

        "destination": "",
        "departure_city": "",
        "start_date": "",
        "end_date": "",
        "days": None,
        "travelers": None,
        "budget": None,

        "preferences": {},
        "constraints": {},
        "missing_fields": [],

        "primary_intent": "general_chat",
        "secondary_intents": [],
        "task_list": [],
        "current_task_index": 0,

        "rag_context": "",
        "rag_query_focus": "general",
        "rag_query_terms": [],
        "rag_query_text": "",
        "rag_retrieval_mode": "",
        "rag_configured_retrieval_mode": "",
        "rag_hit_count": 0,
        "rag_vector_error": "",
        "rag_index_status": {},
        "candidate_attractions": [],
        "candidate_foods": [],
        "transport_result": {},
        "budget_result": {},
        "itinerary": {},

        "need_human_input": False,
        "human_question": "",
        "human_options": [],
        "human_feedback": "",
        "state_snapshot": {},

        "data": {},
        "reference_summaries": [],
        "final_answer": "",

        "raw_sources": [],
        "tool_calls": [],
        "node_logs": [],
        "error": None,
    }


def build_state_snapshot(state: TravelAgentState) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}

    for key in SNAPSHOT_ALLOWED_KEYS:
        if key in state:
            snapshot[key] = deepcopy(state[key])

    return snapshot


def _merge_dict(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)

    for key, value in incoming.items():
        if (
                key in merged
                and isinstance(merged[key], dict)
                and isinstance(value, dict)
        ):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)

    return merged


def _apply_previous_state(
        state: TravelAgentState,
        previous_state: dict[str, Any] | None,
) -> TravelAgentState:
    if not previous_state:
        return state

    safe_previous_state = {
        key: value
        for key, value in previous_state.items()
        if key in SNAPSHOT_ALLOWED_KEYS
    }

    return _merge_dict(state, safe_previous_state)  # type: ignore[return-value]


def _apply_extra_inputs(
        state: TravelAgentState,
        extra_inputs: dict[str, Any] | None,
) -> TravelAgentState:
    if not extra_inputs:
        return state

    for key, value in extra_inputs.items():
        if key not in EXTRA_INPUT_ALLOWED_KEYS:
            continue

        if key in {"preferences", "constraints"}:
            existing_value = state.get(key, {})
            if isinstance(existing_value, dict) and isinstance(value, dict):
                state[key] = _merge_dict(existing_value, value)  # type: ignore[literal-required]
            continue

        state[key] = deepcopy(value)  # type: ignore[literal-required]

    return state


def create_initial_state(
        message: str,
        session_id: str = "default_session",
        planning_mode: str = "standard",
        previous_state: dict[str, Any] | None = None,
        extra_inputs: dict[str, Any] | None = None,
) -> TravelAgentState:
    state = create_empty_state()

    state = _apply_previous_state(state, previous_state)

    normalized_planning_mode = normalize_planning_mode(planning_mode)

    state["message"] = message
    state["session_id"] = session_id or "default_session"
    state["trace_id"] = create_trace_id()
    state["planning_mode"] = normalized_planning_mode
    state["retrieval_config"] = get_plan_mode_config(normalized_planning_mode)

    state = _apply_extra_inputs(state, extra_inputs)

    state["state_snapshot"] = build_state_snapshot(state)

    return state


def build_tool_call_trace(
        tool_name: str,
        input_summary: dict[str, Any] | None = None,
        output_summary: dict[str, Any] | None = None,
        success: bool = True,
        elapsed_ms: float = 0.0,
        error: str = "",
) -> ToolCallTrace:
    return {
        "tool_name": tool_name,
        "input_summary": input_summary or {},
        "output_summary": output_summary or {},
        "success": success,
        "elapsed_ms": elapsed_ms,
        "error": error,
    }


def run_with_tool_trace(
        state: TravelAgentState,
        tool_name: str,
        input_summary: dict[str, Any],
        func,
) -> dict[str, Any]:
    start_time = perf_counter()

    try:
        data = func()
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={"result_type": type(data).__name__},
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

        state.setdefault("tool_calls", []).append(trace)

        return {
            "data": data,
            "trace": trace,
        }

    except Exception as exc:
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={},
            success=False,
            elapsed_ms=elapsed_ms,
            error=str(exc),
        )

        state.setdefault("tool_calls", []).append(trace)

        return {
            "data": {},
            "trace": trace,
        }


def build_raw_source(
        source: str,
        chunk_index: int,
        content_preview: str,
        score: float,
        metadata: dict[str, Any] | None = None,
) -> RawSource:
    return {
        "source": source,
        "chunk_index": chunk_index,
        "content_preview": content_preview,
        "score": score,
        "metadata": metadata or {},
    }


def build_reference_summary(
        title: str,
        summary: str,
        source_label: str,
        uncertainty: str = "",
) -> ReferenceSummary:
    return {
        "title": title,
        "summary": summary,
        "source_label": source_label,
        "uncertainty": uncertainty,
    }
