# backend/travel_graph.py

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

from backend.llm_client import call_json_llm
from backend.prompts.travel_prompts import (
    FINAL_ANSWER_SYSTEM_PROMPT,
    build_final_answer_payload,
)
from backend.tracing import build_node_log
from backend.travel_state import TravelAgentState, build_state_snapshot
from backend.travel_tools import (
    apply_attraction_recommend_result,
    apply_budget_estimate_result,
    apply_check_required_info_result,
    apply_destination_rag_result,
    apply_detect_task_list_result,
    apply_extract_trip_info_result,
    apply_food_recommend_result,
    apply_generate_itinerary_result,
    apply_optimize_itinerary_result,
    apply_route_primary_intent_result,
    apply_transport_suggest_result,
    attraction_recommend_tool,
    budget_estimate_tool,
    check_required_info_tool,
    destination_rag_tool,
    detect_task_list_tool,
    extract_trip_info_tool,
    food_recommend_tool,
    generate_itinerary_tool,
    optimize_itinerary_tool,
    route_primary_intent_tool,
    transport_suggest_tool,
)


def _summarize_state(state: TravelAgentState) -> dict[str, Any]:
    """生成节点日志里使用的低噪声 State 摘要，避免把完整 RAG 和行程塞进日志。"""

    return {
        "trace_id": state.get("trace_id", ""),
        "primary_intent": state.get("primary_intent", "general_chat"),
        "destination": state.get("destination", ""),
        "days": state.get("days"),
        "travelers": state.get("travelers"),
        "budget": state.get("budget"),
        "need_human_input": state.get("need_human_input", False),
        "task_statuses": [
            {
                "task_type": task.get("task_type", ""),
                "status": task.get("status", ""),
            }
            for task in state.get("task_list", [])
        ],
        "has_itinerary": bool(state.get("itinerary")),
        "error": state.get("error"),
    }


def _run_node(
        state: TravelAgentState,
        node_name: str,
        handler: Callable[[TravelAgentState], TravelAgentState],
) -> TravelAgentState:
    """统一包一层节点执行、耗时统计、错误捕获和 node_logs 记录。"""

    start_time = perf_counter()
    input_summary = _summarize_state(state)

    try:
        new_state = handler(state)
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        new_state.setdefault("node_logs", []).append(
            build_node_log(
                node_name=node_name,
                status="success",
                input_summary=input_summary,
                output_summary=_summarize_state(new_state),
                elapsed_ms=elapsed_ms,
                error="",
            )
        )
        new_state["state_snapshot"] = build_state_snapshot(new_state)
        return new_state

    except Exception as exc:
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        state["error"] = f"{node_name} 执行失败：{exc}"
        state.setdefault("node_logs", []).append(
            build_node_log(
                node_name=node_name,
                status="failed",
                input_summary=input_summary,
                output_summary=_summarize_state(state),
                elapsed_ms=elapsed_ms,
                error=str(exc),
            )
        )
        state["state_snapshot"] = build_state_snapshot(state)
        return state


def _has_pending_task(state: TravelAgentState, task_type: str) -> bool:
    for task in state.get("task_list", []):
        if task.get("task_type") == task_type and task.get("status") == "pending":
            return True

    return False


def parse_user_request_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        tool_result = extract_trip_info_tool(inner_state)
        return apply_extract_trip_info_result(inner_state, tool_result)

    return _run_node(state, "parse_user_request_node", handler)


def route_primary_intent_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        tool_result = route_primary_intent_tool(inner_state)
        return apply_route_primary_intent_result(inner_state, tool_result)

    return _run_node(state, "route_primary_intent_node", handler)


def check_required_info_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        tool_result = check_required_info_tool(inner_state)
        return apply_check_required_info_result(inner_state, tool_result)

    return _run_node(state, "check_required_info_node", handler)


def detect_task_list_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        tool_result = detect_task_list_tool(inner_state)
        return apply_detect_task_list_result(inner_state, tool_result)

    return _run_node(state, "detect_task_list_node", handler)


def retrieve_context_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        if not _has_pending_task(inner_state, "destination_rag"):
            return inner_state

        tool_result = destination_rag_tool(inner_state)
        return apply_destination_rag_result(inner_state, tool_result)

    return _run_node(state, "retrieve_context_node", handler)


def execute_task_list_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        if _has_pending_task(inner_state, "attraction_recommend"):
            inner_state = apply_attraction_recommend_result(
                inner_state,
                attraction_recommend_tool(inner_state),
            )

        if _has_pending_task(inner_state, "food_recommend"):
            inner_state = apply_food_recommend_result(
                inner_state,
                food_recommend_tool(inner_state),
            )

        if _has_pending_task(inner_state, "transport_suggest"):
            inner_state = apply_transport_suggest_result(
                inner_state,
                transport_suggest_tool(inner_state),
            )

        if _has_pending_task(inner_state, "optimize_itinerary"):
            inner_state = apply_optimize_itinerary_result(
                inner_state,
                optimize_itinerary_tool(inner_state),
            )

        if _has_pending_task(inner_state, "budget_estimate"):
            inner_state = apply_budget_estimate_result(
                inner_state,
                budget_estimate_tool(inner_state),
            )

        if _has_pending_task(inner_state, "generate_itinerary"):
            inner_state = apply_generate_itinerary_result(
                inner_state,
                generate_itinerary_tool(inner_state),
            )

        return inner_state

    return _run_node(state, "execute_task_list_node", handler)


def check_plan_conflict_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        budget_result = inner_state.get("budget_result", {})
        budget_status = budget_result.get("status", "")

        if budget_status in {"slightly_over_budget", "over_budget"}:
            if inner_state.get("constraints", {}).get("accept_over_budget"):
                inner_state["need_human_input"] = False
                inner_state["human_question"] = ""
                inner_state["human_options"] = []
                inner_state["state_snapshot"] = build_state_snapshot(inner_state)
                return inner_state

            estimated_total = budget_result.get("estimated_total")
            user_budget = budget_result.get("user_budget")

            inner_state["need_human_input"] = True
            inner_state["human_question"] = (
                "当前预算估算与用户预算存在冲突。"
                f"系统估算约 {estimated_total} 元，用户预算为 {user_budget} 元。"
                "你希望我优先按哪个方向调整？"
            )
            inner_state["human_options"] = [
                "压缩住宿和餐饮，尽量保持原预算",
                "减少景点或降低行程强度",
                "接受适度超预算，优先保证体验",
                "缩短旅行天数或提高总预算",
            ]
            inner_state["state_snapshot"] = build_state_snapshot(inner_state)
            return inner_state

        # 注意这里：如果没有冲突，需要清理上一轮可能遗留的人机确认状态。
        if not inner_state.get("missing_fields"):
            inner_state["need_human_input"] = False
            inner_state["human_question"] = ""
            inner_state["human_options"] = []

        inner_state["state_snapshot"] = build_state_snapshot(inner_state)
        return inner_state

    return _run_node(state, "check_plan_conflict_node", handler)


def _clean_display_text(value: str, *, max_length: int = 140) -> str:
    cleaned = " ".join((value or "").replace("#", " ").split())
    if len(cleaned) > max_length:
        return cleaned[:max_length].rstrip() + "..."
    return cleaned


def _infer_qa_focus(message: str, state: TravelAgentState) -> str:
    focus = state.get("rag_query_focus")
    if isinstance(focus, str) and focus and focus != "general":
        return focus

    if any(keyword in message for keyword in ["多久", "多长", "几小时", "安排多久", "时长"]):
        return "duration"
    if any(keyword in message for keyword in ["美食", "吃什么", "小吃", "餐厅", "菜"]):
        return "food"
    if any(keyword in message for keyword in ["怎么去", "交通", "高铁", "地铁", "公交", "打车"]):
        return "transport"
    if any(keyword in message for keyword in ["预算", "够不够", "费用", "多少钱", "省钱"]):
        return "budget"
    if any(keyword in message for keyword in ["亲子", "孩子", "老人", "家庭", "父母"]):
        return "family"
    return "general"


def _split_evidence_sentences(text: str) -> list[str]:
    normalized = " ".join((text or "").replace("#", " ").split())
    if not normalized:
        return []

    pieces = []
    for raw_piece in normalized.replace("。", "。|").replace("；", "；|").replace(".", ".|").split("|"):
        piece = raw_piece.strip(" -：:;；")
        if len(piece) >= 8:
            pieces.append(piece)
    return pieces


def _pick_qa_evidence_points(state: TravelAgentState, message: str, *, limit: int = 3) -> list[str]:
    query_terms = []
    for term in [
        "西湖", "灵隐寺", "飞来峰", "龙井", "九溪", "运河",
        "宽窄巷子", "锦里", "熊猫", "春熙路", "太古里",
        "外滩", "陆家嘴", "豫园", "南京路", "武康路",
        "多久", "时长", "美食", "交通", "预算", "亲子", "孩子", "老人", "适合",
    ]:
        if term in message:
            query_terms.append(term)

    focus = _infer_qa_focus(message, state)
    focus_terms = {
        "duration": ["适合", "安排", "半天", "一天", "小时", "节奏"],
        "food": ["美食", "小吃", "餐饮", "菜", "餐厅", "排队"],
        "transport": ["交通", "高铁", "地铁", "公交", "打车", "换乘"],
        "budget": ["预算", "住宿", "餐饮", "交通", "门票", "费用"],
        "family": ["亲子", "家庭", "孩子", "老人", "轻松", "步行"],
        "general": ["适合", "推荐", "注意", "建议"],
    }.get(focus, [])

    candidates: list[tuple[float, str]] = []
    for source in state.get("raw_sources", []):
        if not isinstance(source, dict):
            continue
        preview = str(source.get("content_preview", ""))
        for sentence in _split_evidence_sentences(preview):
            score = 0.0
            for term in query_terms:
                if term and term in sentence:
                    score += 2.0
            for term in focus_terms:
                if term and term in sentence:
                    score += 1.0
            if state.get("destination") and state.get("destination") in sentence:
                score += 0.5
            if score > 0:
                candidates.append((score, _clean_display_text(sentence, max_length=110)))

    candidates.sort(key=lambda item: item[0], reverse=True)

    points: list[str] = []
    for _, sentence in candidates:
        if sentence not in points:
            points.append(sentence)
        if len(points) >= limit:
            break

    if points:
        return points

    for summary in state.get("reference_summaries", []):
        if not isinstance(summary, dict):
            continue
        text = _clean_display_text(str(summary.get("summary", "")), max_length=120)
        if text and text not in points:
            points.append(text)
        if len(points) >= limit:
            break

    return points


def _build_rule_travel_qa_answer(state: TravelAgentState) -> str:
    destination = state.get("destination", "目的地")
    message = state.get("message", "")
    focus = _infer_qa_focus(message, state)
    evidence_points = _pick_qa_evidence_points(state, message)

    if not evidence_points:
        return (
            f"关于 {destination}，当前本地知识库没有命中足够可靠的资料。"
            "我可以先给保守方向，但开放时间、实时价格、门票和交通班次需要你出行前再次确认。"
        )

    prefix_map = {
        "duration": f"关于 {destination} 的游玩时长，我会按本地资料保守判断：",
        "food": f"关于 {destination} 的美食选择，可以先看这几个方向：",
        "transport": f"关于 {destination} 的交通安排，可以先按这些原则判断：",
        "budget": f"关于 {destination} 的预算问题，可以先参考这些资料：",
        "family": f"关于 {destination} 是否适合家庭或亲子出行，可以这样看：",
        "crowd": f"关于 {destination} 的人流和排队问题，可以先注意：",
        "attraction": f"关于 {destination} 的景点选择，可以先参考：",
        "general": f"关于 {destination}，本地知识库里比较相关的信息是：",
    }

    numbered_points = "；".join(f"{index}. {point}" for index, point in enumerate(evidence_points, start=1))
    uncertainty = "这些资料适合做规划参考，但实时开放时间、票价、排队情况和交通班次仍需出行前确认。"
    return f"{prefix_map.get(focus, prefix_map['general'])}{numbered_points}。{uncertainty}"


def _build_rule_final_answer(inner_state: TravelAgentState) -> str:
    if inner_state.get("need_human_input"):
        return inner_state.get(
            "human_question",
            "为了继续生成更可靠的旅行方案，请补充或确认关键信息。",
        )

    primary_intent = inner_state.get("primary_intent", "general_chat")

    if primary_intent == "general_chat":
        return "我可以帮你做旅行规划、预算估算、美食推荐、交通建议和行程调整。你可以直接描述目的地、天数、人数、预算和偏好。"

    destination = inner_state.get("destination", "目的地")
    days = inner_state.get("days")
    travelers = inner_state.get("travelers")
    budget_result = inner_state.get("budget_result", {})
    itinerary = inner_state.get("itinerary", {})
    foods = inner_state.get("candidate_foods", [])
    transport_result = inner_state.get("transport_result", {})

    daily_plans = itinerary.get("daily_plans", [])
    budget_status = budget_result.get("status", "unknown")
    estimated_total = budget_result.get("estimated_total")

    if primary_intent == "budget_check" and budget_result:
        status = budget_result.get("status", "unknown")
        estimated = budget_result.get("estimated_total")
        user_budget = budget_result.get("user_budget")
        advice = "；".join(budget_result.get("advice", [])[:2])
        return f"按当前信息估算，{destination} {days or ''} 天、{travelers or 1} 人出行约需 {estimated} 元，用户预算为 {user_budget} 元，预算状态为 {status}。{advice} 实时酒店、车票和门票价格仍需出行前确认。"

    if primary_intent == "food_recommend" and foods:
        food_names = "、".join([item.get("name", "") for item in foods[:5] if item.get("name")])
        return f"根据当前资料，{destination} 可以优先考虑这些美食：{food_names}。具体店铺营业时间和排队情况建议出行前再次确认。"

    if primary_intent == "transport_suggest" and transport_result:
        options = transport_result.get("recommended_options", [])
        if options:
            first_option = options[0]
            return f"从 {inner_state.get('departure_city', '出发地')} 到 {destination}，优先建议 {first_option.get('mode', '公共交通')}。{first_option.get('reason', '')} 实时班次和价格需要出行前确认。"

    if primary_intent == "travel_qa":
        return _build_rule_travel_qa_answer(inner_state)

    if primary_intent == "travel_modify" and itinerary:
        optimization = itinerary.get("optimization", {})
        modifications = optimization.get("modifications", []) if isinstance(optimization, dict) else []
        modification_text = "；".join([item.get("description", "") for item in modifications if isinstance(item, dict)])
        if not modification_text:
            modification_text = "已记录你的反馈，并对行程做了轻量调整。"
        return f"已根据你的反馈优化 {destination} 行程。{modification_text} 当前预算、开放时间和交通班次仍建议出行前再次确认。"

    answer_parts = [f"已为你生成 {destination} {days or ''} 天旅行方案。"]

    if travelers:
        answer_parts.append(f"本次按 {travelers} 人出行估算。")

    if estimated_total is not None:
        answer_parts.append(
            f"当前预算估算约 {estimated_total} 元，预算状态为 {budget_status}。"
        )

    if daily_plans:
        day_titles = [
            f"第 {item.get('day')} 天：{item.get('theme', '')}"
            for item in daily_plans
        ]
        answer_parts.append("行程主线：" + "；".join(day_titles) + "。")

    if inner_state.get("reference_summaries"):
        answer_parts.append("方案已结合本地旅行知识库资料，但开放时间、实时价格和交通班次仍建议出行前再次确认。")

    return "".join(answer_parts)


def final_answer_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        fallback_answer = _build_rule_final_answer(inner_state)

        llm_result = call_json_llm(
            system_prompt=FINAL_ANSWER_SYSTEM_PROMPT,
            user_payload=build_final_answer_payload(inner_state),
            max_tokens=1000,
        )

        if llm_result.success:
            answer = llm_result.data.get("answer")
            if isinstance(answer, str) and answer.strip():
                inner_state["final_answer"] = answer.strip()
                return inner_state

        inner_state["final_answer"] = fallback_answer
        return inner_state

    return _run_node(state, "final_answer_node", handler)


def _build_display_data(state: TravelAgentState) -> dict[str, Any]:
    summary = {
        "destination": state.get("destination", ""),
        "departure_city": state.get("departure_city", ""),
        "start_date": state.get("start_date", ""),
        "end_date": state.get("end_date", ""),
        "days": state.get("days"),
        "travelers": state.get("travelers"),
        "budget": state.get("budget"),
        "planning_mode": state.get("planning_mode", "standard"),
        "preferences": state.get("preferences", {}),
        "constraints": state.get("constraints", {}),
        "missing_fields": state.get("missing_fields", []),
    }

    planning_progress = [
        {
            "task_type": task.get("task_type", ""),
            "task_label": task.get("task_label", ""),
            "status": task.get("status", "pending"),
            "output_summary": task.get("output_summary", {}),
            "error": task.get("error", ""),
        }
        for task in state.get("task_list", [])
    ]

    if state.get("need_human_input"):
        next_actions = ["补充信息或选择一个调整方向后，前端把 state_snapshot 作为 previous_state 传回。"]
    else:
        next_actions = [
            "可以继续要求放慢节奏、增加美食、压缩预算或替换某一天安排。",
            "出发前需要再次确认实时票价、开放时间、天气和交通班次。",
        ]

    rag_diagnostics = {
        "query_focus": state.get("rag_query_focus", "general"),
        "query_terms": state.get("rag_query_terms", []),
        "query_text": state.get("rag_query_text", ""),
        "retrieval_mode": state.get("rag_retrieval_mode", ""),
        "configured_retrieval_mode": state.get("rag_configured_retrieval_mode", ""),
        "hit_count": state.get("rag_hit_count", len(state.get("raw_sources", []))),
        "source_count": len(state.get("raw_sources", [])),
        "reference_count": len(state.get("reference_summaries", [])),
        "vector_error": state.get("rag_vector_error", ""),
        "index_status": state.get("rag_index_status", {}),
    }

    return {
        "summary": summary,
        "planning_progress": planning_progress,
        "attractions": state.get("candidate_attractions", []),
        "foods": state.get("candidate_foods", []),
        "transport_result": state.get("transport_result", {}),
        "budget_result": state.get("budget_result", {}),
        "itinerary": state.get("itinerary", {}),
        "reference_summaries": state.get("reference_summaries", []),
        "rag_diagnostics": rag_diagnostics,
        "next_actions": next_actions,
    }


def build_response_node(state: TravelAgentState) -> TravelAgentState:
    def handler(inner_state: TravelAgentState) -> TravelAgentState:
        inner_state["data"] = _build_display_data(inner_state)

        if not inner_state.get("final_answer"):
            if inner_state.get("need_human_input"):
                inner_state["final_answer"] = inner_state.get(
                    "human_question",
                    "为了继续规划，请补充必要信息。",
                )
            elif inner_state.get("error"):
                inner_state["final_answer"] = "本轮规划没有完整完成，请根据错误信息定位问题。"
            else:
                inner_state["final_answer"] = "本轮旅行规划流程已执行完成。"

        inner_state["state_snapshot"] = build_state_snapshot(inner_state)
        return inner_state

    return _run_node(state, "build_response_node", handler)


def route_after_parse(state: TravelAgentState) -> str:
    if state.get("error"):
        return "build_response"

    return "route_primary_intent"


def route_after_required_info_check(state: TravelAgentState) -> str:
    if state.get("error"):
        return "build_response"

    if state.get("need_human_input"):
        return "build_response"

    return "detect_task_list"


def route_after_conflict_check(state: TravelAgentState) -> str:
    if state.get("error"):
        return "build_response"

    return "final_answer"


_COMPILED_GRAPH = None


def build_travel_graph():
    """构建 TravelPilot 的 LangGraph 工作流。"""

    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "缺少 langgraph 依赖。请先执行：pip install -r requirements.txt"
        ) from exc

    workflow = StateGraph(TravelAgentState)

    workflow.add_node("parse_user_request", parse_user_request_node)
    workflow.add_node("route_primary_intent", route_primary_intent_node)
    workflow.add_node("check_required_info", check_required_info_node)
    workflow.add_node("detect_task_list", detect_task_list_node)
    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("execute_task_list", execute_task_list_node)
    workflow.add_node("check_plan_conflict", check_plan_conflict_node)
    workflow.add_node("final_answer", final_answer_node)
    workflow.add_node("build_response", build_response_node)

    workflow.set_entry_point("parse_user_request")

    workflow.add_conditional_edges(
        "parse_user_request",
        route_after_parse,
        {
            "route_primary_intent": "route_primary_intent",
            "build_response": "build_response",
        },
    )

    workflow.add_edge("route_primary_intent", "check_required_info")

    workflow.add_conditional_edges(
        "check_required_info",
        route_after_required_info_check,
        {
            "detect_task_list": "detect_task_list",
            "build_response": "build_response",
        },
    )

    workflow.add_edge("detect_task_list", "retrieve_context")
    workflow.add_edge("retrieve_context", "execute_task_list")
    workflow.add_edge("execute_task_list", "check_plan_conflict")

    workflow.add_conditional_edges(
        "check_plan_conflict",
        route_after_conflict_check,
        {
            "final_answer": "final_answer",
            "build_response": "build_response",
        },
    )

    workflow.add_edge("final_answer", "build_response")
    workflow.add_edge("build_response", END)

    return workflow.compile()


def get_travel_graph():
    global _COMPILED_GRAPH

    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_travel_graph()

    return _COMPILED_GRAPH


def run_travel_agent(initial_state: TravelAgentState) -> TravelAgentState:
    """API 层调用的唯一 Agent 入口。"""

    graph = get_travel_graph()
    final_state = graph.invoke(initial_state)
    return final_state
