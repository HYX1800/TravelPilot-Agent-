# backend/travel_tools.py

from __future__ import annotations

import re
from copy import deepcopy
from time import perf_counter
from typing import Any

from backend.llm_client import call_json_llm
from backend.prompts.travel_prompts import (
    INTENT_DETECTION_SYSTEM_PROMPT,
    TASK_DECOMPOSITION_SYSTEM_PROMPT,
    TRIP_INFO_EXTRACTION_SYSTEM_PROMPT,
    build_intent_detection_payload,
    build_task_decomposition_payload,
    build_trip_info_extraction_payload,
)
from backend.rag.service import search_travel_knowledge
from backend.travel_state import (
    TravelAgentState,
    build_state_snapshot,
    build_tool_call_trace,
)


COMMON_DESTINATIONS = [
    "北京", "上海", "广州", "深圳", "杭州", "苏州", "南京", "成都", "重庆",
    "西安", "长沙", "武汉", "厦门", "青岛", "大理", "丽江", "三亚", "桂林",
    "张家界", "黄山", "哈尔滨", "呼伦贝尔", "新疆", "西藏", "云南", "贵州",
    "日本", "韩国", "泰国", "新加坡", "马来西亚", "越南", "法国", "意大利",
]

REQUIRED_FIELDS = ["destination", "days", "travelers", "budget"]

FIELD_LABELS = {
    "destination": "目的地",
    "days": "旅行天数",
    "travelers": "出行人数",
    "budget": "总预算",
}

CHINESE_NUMBER_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _chinese_number_to_int(value: str) -> int | None:
    value = value.strip()

    if value.isdigit():
        return int(value)

    if value in CHINESE_NUMBER_MAP:
        return CHINESE_NUMBER_MAP[value]

    if value.startswith("十") and len(value) == 2:
        tail = CHINESE_NUMBER_MAP.get(value[1])
        if tail is not None:
            return 10 + tail

    if value.endswith("十") and len(value) == 2:
        head = CHINESE_NUMBER_MAP.get(value[0])
        if head is not None:
            return head * 10

    if "十" in value and len(value) == 3:
        head = CHINESE_NUMBER_MAP.get(value[0])
        tail = CHINESE_NUMBER_MAP.get(value[2])
        if head is not None and tail is not None:
            return head * 10 + tail

    return None


def _extract_days_from_text(text: str) -> int | None:
    patterns = [
        r"(\d+|[一二两三四五六七八九十]{1,3})\s*(?:天|日)",
        r"玩\s*(\d+|[一二两三四五六七八九十]{1,3})\s*(?:天|日)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue

        return _chinese_number_to_int(match.group(1))

    return None


def _extract_budget_from_text(text: str) -> float | None:
    patterns = [
        r"预算\s*(\d+(?:\.\d+)?)\s*(?:元|块|人民币|rmb|RMB)?",
        r"(\d+(?:\.\d+)?)\s*(?:元|块|人民币)\s*(?:预算|以内|左右)?",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue

        return float(match.group(1))

    return None


def _extract_travelers_from_text(text: str) -> int | None:
    if any(keyword in text for keyword in ["我和女朋友", "我和男朋友", "情侣", "两个人", "2个人", "二人"]):
        return 2

    if any(keyword in text for keyword in ["一家三口", "三口之家"]):
        return 3

    if any(keyword in text for keyword in ["一个人", "独自", "单人"]):
        return 1

    pattern = r"(\d+|[一二两三四五六七八九十]{1,3})\s*(?:个人|人|位)"
    match = re.search(pattern, text)
    if match:
        return _chinese_number_to_int(match.group(1))

    return None



def _extract_route_cities_from_text(text: str) -> tuple[str, str]:
    """抽取“从 A 去/到 B”这类句子中的出发城市和目的地。

    注意这里不能只靠贪婪正则。比如“从上海到杭州怎么去比较方便”
    里，朴素正则容易把目的地吃成“杭州怎么去”。所以先用常见城市
    做确定性匹配，再用正则兜底。
    """

    for departure_city in COMMON_DESTINATIONS:
        for destination in COMMON_DESTINATIONS:
            if departure_city == destination:
                continue

            route_patterns = [
                f"从{departure_city}到{destination}",
                f"从{departure_city}去{destination}",
                f"由{departure_city}到{destination}",
                f"由{departure_city}去{destination}",
                f"{departure_city}出发到{destination}",
                f"{departure_city}出发去{destination}",
            ]

            if any(pattern in text for pattern in route_patterns):
                return departure_city, destination

    patterns = [
        r"(?:从|由)([\u4e00-\u9fa5]{2,8})(?:出发)?(?:去|到)([\u4e00-\u9fa5]{2,8})(?:玩|旅游|旅行|待|住|逛|吃)",
        r"([\u4e00-\u9fa5]{2,8})(?:出发)(?:去|到)([\u4e00-\u9fa5]{2,8})(?:玩|旅游|旅行|待|住|逛|吃)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue

        departure_city = match.group(1)
        destination = match.group(2)

        for city in COMMON_DESTINATIONS:
            if city in departure_city:
                departure_city = city
                break

        for city in COMMON_DESTINATIONS:
            if city in destination:
                destination = city
                break

        return departure_city, destination

    return "", ""


def _extract_destination_from_text(text: str) -> str:
    for destination in COMMON_DESTINATIONS:
        if destination in text:
            return destination

    patterns = [
        r"(?:去|到|在)([\u4e00-\u9fa5]{2,8})(?:玩|旅游|旅行|待|住|逛|吃)",
        r"([\u4e00-\u9fa5]{2,8})(?:三日游|两日游|一日游|自由行|旅行|旅游)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)

    return ""


def _extract_preferences_from_text(text: str) -> dict[str, Any]:
    preferences: dict[str, Any] = {}
    interests: list[str] = []

    if any(keyword in text for keyword in ["自然", "风景", "山水", "公园", "湖", "海边"]):
        interests.append("nature")

    if any(keyword in text for keyword in ["美食", "小吃", "吃", "餐厅"]):
        interests.append("food")

    if any(keyword in text for keyword in ["博物馆", "历史", "文化", "古迹"]):
        interests.append("culture")

    if any(keyword in text for keyword in ["购物", "商场", "买东西"]):
        interests.append("shopping")

    if interests:
        preferences["interests"] = list(dict.fromkeys(interests))

    if any(keyword in text for keyword in ["轻松", "不赶", "慢一点", "休闲"]):
        preferences["pace"] = "relaxed"
        preferences["pace_label"] = "轻松"

    if any(keyword in text for keyword in ["紧凑", "多玩点", "特种兵"]):
        preferences["pace"] = "intensive"
        preferences["pace_label"] = "紧凑"

    if any(keyword in text for keyword in ["女朋友", "男朋友", "情侣"]):
        preferences["relationship"] = "couple"
        preferences["relationship_label"] = "情侣"

    if any(keyword in text for keyword in ["孩子", "亲子", "老人", "父母"]):
        preferences["relationship"] = "family"
        preferences["relationship_label"] = "家庭"

    return preferences


def _extract_constraints_from_text(text: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {}

    if any(keyword in text for keyword in ["不想早起", "不要早起", "别太早"]):
        constraints["avoid_early_start"] = True

    if any(keyword in text for keyword in ["避开人多", "人少一点", "不想排队"]):
        constraints["avoid_crowds"] = True

    if any(keyword in text for keyword in ["预算有限", "省钱", "便宜点", "压缩", "控制预算", "保持原预算"]):
        constraints["cost_sensitive"] = True

    return constraints


def _extract_human_feedback_by_rule(state: TravelAgentState) -> str:
    """从本轮输入中识别对上一轮方案的反馈。

    注意这里不是普通信息抽取，而是多轮链路的桥：
    前端把 previous_state 传回后，本轮 message 往往就是用户对 human_question
    的选择或自由修改意见。
    """

    message = state.get("message", "").strip()
    if not message:
        return state.get("human_feedback", "")

    has_previous_plan = bool(state.get("itinerary"))
    was_waiting_for_human = bool(state.get("need_human_input"))

    feedback_keywords = [
        "压缩", "保持原预算", "减少", "降低", "便宜", "省钱",
        "接受", "超预算", "缩短", "提高预算", "提高总预算",
        "换", "调整", "不要", "增加", "太赶", "太贵", "按", "选择",
    ]

    if was_waiting_for_human:
        return message

    if has_previous_plan and any(keyword in message for keyword in feedback_keywords):
        return message

    return state.get("human_feedback", "")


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


def _pick_value(existing_value: Any, extracted_value: Any) -> Any:
    if existing_value not in [None, "", [], {}]:
        return existing_value

    return extracted_value


def _is_missing_value(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _get_missing_fields(data: dict[str, Any]) -> list[str]:
    return _get_missing_fields_by_required_fields(data, REQUIRED_FIELDS)


def _get_missing_fields_by_required_fields(
        data: dict[str, Any],
        required_fields: list[str],
) -> list[str]:
    missing_fields: list[str] = []

    for field_name in required_fields:
        if _is_missing_value(data.get(field_name)):
            missing_fields.append(field_name)

    return missing_fields


def _to_int_or_none(value: Any) -> int | None:
    if value in [None, ""]:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return int(value)

    if isinstance(value, str):
        value = value.strip()
        if value.isdigit():
            return int(value)
        return _chinese_number_to_int(value)

    return None


def _to_float_or_none(value: Any) -> float | None:
    if value in [None, ""]:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        clean_value = value.strip().replace(",", "")
        match = re.search(r"\d+(?:\.\d+)?", clean_value)
        if match:
            return float(match.group(0))

    return None


def _to_str(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def _to_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _normalize_trip_info_data(raw_data: dict[str, Any]) -> dict[str, Any]:
    preferences = _to_dict(raw_data.get("preferences"))
    constraints = _to_dict(raw_data.get("constraints"))

    return {
        "destination": _to_str(raw_data.get("destination")),
        "departure_city": _to_str(raw_data.get("departure_city")),
        "start_date": _to_str(raw_data.get("start_date")),
        "end_date": _to_str(raw_data.get("end_date")),
        "days": _to_int_or_none(raw_data.get("days")),
        "travelers": _to_int_or_none(raw_data.get("travelers")),
        "budget": _to_float_or_none(raw_data.get("budget")),
        "preferences": preferences,
        "constraints": constraints,
        "human_feedback": _to_str(raw_data.get("human_feedback")),
    }


def _merge_extracted_trip_info(
        base_data: dict[str, Any],
        incoming_data: dict[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(base_data)

    for field_name in [
        "destination",
        "departure_city",
        "start_date",
        "end_date",
        "days",
        "travelers",
        "budget",
        "human_feedback",
    ]:
        incoming_value = incoming_data.get(field_name)
        if not _is_missing_value(incoming_value):
            merged[field_name] = incoming_value

    merged["preferences"] = _merge_dict(
        merged.get("preferences", {}),
        incoming_data.get("preferences", {}),
    )
    merged["constraints"] = _merge_dict(
        merged.get("constraints", {}),
        incoming_data.get("constraints", {}),
    )

    return merged


def _extract_trip_info_by_rule(state: TravelAgentState) -> dict[str, Any]:
    message = state.get("message", "")

    extracted_departure_city, route_destination = _extract_route_cities_from_text(message)
    extracted_destination = route_destination or _extract_destination_from_text(message)
    extracted_days = _extract_days_from_text(message)
    extracted_travelers = _extract_travelers_from_text(message)
    extracted_budget = _extract_budget_from_text(message)
    extracted_preferences = _extract_preferences_from_text(message)
    extracted_constraints = _extract_constraints_from_text(message)

    preferences = _merge_dict(
        state.get("preferences", {}),
        extracted_preferences,
    )

    constraints = _merge_dict(
        state.get("constraints", {}),
        extracted_constraints,
    )

    return {
        "destination": _pick_value(state.get("destination", ""), extracted_destination),
        "departure_city": _pick_value(state.get("departure_city", ""), extracted_departure_city),
        "start_date": state.get("start_date", ""),
        "end_date": state.get("end_date", ""),
        "days": _pick_value(state.get("days"), extracted_days),
        "travelers": _pick_value(state.get("travelers"), extracted_travelers),
        "budget": _pick_value(state.get("budget"), extracted_budget),
        "preferences": preferences,
        "constraints": constraints,
        "human_feedback": _extract_human_feedback_by_rule(state),
    }


def _detect_intent_by_rule(state: TravelAgentState) -> dict[str, Any]:
    message = state.get("message", "")

    modify_keywords = [
        "改", "调整", "换", "不要", "增加", "减少", "太赶", "太贵",
        "压缩", "保持原预算", "接受", "超预算", "缩短", "提高预算", "提高总预算",
        "降低", "便宜", "省钱",
    ]

    if state.get("human_feedback") and (
            state.get("itinerary")
            or state.get("need_human_input")
            or state.get("budget_result")
            or state.get("candidate_attractions")
            or state.get("candidate_foods")
    ):
        return {
            "primary_intent": "travel_modify",
            "secondary_intents": [],
            "reason": "用户正在基于上一轮方案、预算冲突或工具结果提供反馈",
        }

    if any(keyword in message for keyword in modify_keywords):
        if state.get("itinerary") or state.get("need_human_input"):
            return {
                "primary_intent": "travel_modify",
                "secondary_intents": [],
                "reason": "用户表达了对已有方案的修改或调整诉求",
            }

    if any(keyword in message for keyword in ["预算", "够不够", "多少钱", "花费", "费用"]):
        if not any(keyword in message for keyword in ["玩", "旅游", "旅行", "行程", "安排", "去", "到", "自由行", "规划", "计划"]):
            return {
                "primary_intent": "budget_check",
                "secondary_intents": [],
                "reason": "用户主要询问预算或费用",
            }

    if any(keyword in message for keyword in ["美食", "吃什么", "小吃", "餐厅"]):
        if not any(keyword in message for keyword in ["行程", "安排", "玩", "旅游", "旅行"]):
            return {
                "primary_intent": "food_recommend",
                "secondary_intents": [],
                "reason": "用户主要询问美食推荐",
            }

    if any(keyword in message for keyword in ["怎么去", "交通", "高铁", "飞机", "路线"]):
        if not any(keyword in message for keyword in ["行程", "安排", "玩", "旅游", "旅行"]):
            return {
                "primary_intent": "transport_suggest",
                "secondary_intents": [],
                "reason": "用户主要询问交通建议",
            }

    if state.get("destination") and any(keyword in message for keyword in ["有什么", "推荐", "适合", "怎么玩", "多久", "够吗", "够不够", "开放", "门票", "值得"]):
        if not any(keyword in message for keyword in ["帮我规划", "做个规划", "完整行程", "生成行程"]):
            return {
                "primary_intent": "travel_qa",
                "secondary_intents": [],
                "reason": "用户围绕目的地提出旅游问答",
            }

    if any(keyword in message for keyword in ["去", "到", "玩", "旅游", "旅行", "自由行", "行程", "安排", "规划", "计划"]):
        return {
            "primary_intent": "travel_planning",
            "secondary_intents": [],
            "reason": "用户表达了生成旅行计划的诉求",
        }

    return {
        "primary_intent": "general_chat",
        "secondary_intents": [],
        "reason": "没有识别到明确旅行规划或工具类需求",
    }


def _get_required_fields_for_intent(primary_intent: str) -> list[str]:
    if primary_intent == "travel_planning":
        return ["destination", "days", "travelers", "budget"]

    if primary_intent == "travel_modify":
        return ["destination"]

    if primary_intent == "budget_check":
        return ["destination", "days", "travelers", "budget"]

    if primary_intent == "food_recommend":
        return ["destination"]

    if primary_intent == "transport_suggest":
        return ["destination", "departure_city"]

    if primary_intent == "travel_qa":
        return ["destination"]

    return []


def _build_human_question(missing_fields: list[str]) -> tuple[str, list[str]]:
    if not missing_fields:
        return "", []

    labels = [FIELD_LABELS.get(field, field) for field in missing_fields]
    question = "为了继续生成可靠的旅行方案，请补充：" + "、".join(labels) + "。"

    options: list[str] = []

    if "budget" in missing_fields:
        options.extend(["1000-2000 元", "2000-4000 元", "4000 元以上"])

    if "travelers" in missing_fields:
        options.extend(["1 人", "2 人", "3-4 人"])

    if "days" in missing_fields:
        options.extend(["1 天", "2-3 天", "4 天以上"])

    return question, options


def extract_trip_info_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "extract_trip_info_tool"

    input_summary = {
        "message": state.get("message", ""),
        "has_previous_destination": bool(state.get("destination")),
        "has_previous_days": bool(state.get("days")),
        "has_previous_budget": bool(state.get("budget")),
    }

    try:
        rule_data = _extract_trip_info_by_rule(state)

        llm_result = call_json_llm(
            system_prompt=TRIP_INFO_EXTRACTION_SYSTEM_PROMPT,
            user_payload=build_trip_info_extraction_payload(state),
        )

        data_source = "rule_fallback"
        llm_error = llm_result.error

        if llm_result.success:
            llm_data = _normalize_trip_info_data(llm_result.data)
            data = _merge_extracted_trip_info(rule_data, llm_data)
            data_source = "llm"
        else:
            data = rule_data

        # 注意：这里先只做“事实抽取”，最终是否追问由 check_required_info_tool
        # 根据 primary_intent 决定，避免旅游问答被完整规划的必填字段误伤。
        missing_fields = _get_missing_fields(data)
        human_question, human_options = _build_human_question(missing_fields)

        data["missing_fields"] = missing_fields
        data["need_human_input"] = bool(missing_fields)
        data["human_question"] = human_question
        data["human_options"] = human_options

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "data_source": data_source,
                "llm_success": llm_result.success,
                "llm_error": llm_error,
                "destination": data.get("destination", ""),
                "departure_city": data.get("departure_city", ""),
                "days": data.get("days"),
                "travelers": data.get("travelers"),
                "budget": data.get("budget"),
                "missing_fields": missing_fields,
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_extract_trip_info_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})
    if not data:
        state["error"] = trace.get("error", "旅行信息抽取失败") if trace else "旅行信息抽取失败"
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    for field_name in [
        "destination",
        "departure_city",
        "start_date",
        "end_date",
        "days",
        "travelers",
        "budget",
        "preferences",
        "constraints",
        "missing_fields",
        "need_human_input",
        "human_question",
        "human_options",
        "human_feedback",
    ]:
        if field_name in data:
            state[field_name] = data[field_name]  # type: ignore[literal-required]

    state["data"] = {
        "summary": {
            "destination": state.get("destination", ""),
            "departure_city": state.get("departure_city", ""),
            "start_date": state.get("start_date", ""),
            "end_date": state.get("end_date", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
            "planning_mode": state.get("planning_mode", "standard"),
            "retrieval_config": state.get("retrieval_config", {}),
            "preferences": state.get("preferences", {}),
            "constraints": state.get("constraints", {}),
            "missing_fields": state.get("missing_fields", []),
        }
    }

    state["state_snapshot"] = build_state_snapshot(state)

    return state


def route_primary_intent_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "route_primary_intent_tool"

    input_summary = {
        "message": state.get("message", ""),
        "destination": state.get("destination", ""),
        "has_itinerary": bool(state.get("itinerary")),
    }

    try:
        rule_data = _detect_intent_by_rule(state)
        llm_result = call_json_llm(
            system_prompt=INTENT_DETECTION_SYSTEM_PROMPT,
            user_payload=build_intent_detection_payload(state),
        )

        allowed_intents = {
            "travel_planning",
            "travel_modify",
            "travel_qa",
            "budget_check",
            "food_recommend",
            "transport_suggest",
            "general_chat",
        }

        data_source = "rule_fallback"
        data = rule_data
        lock_rule_modify = (
            rule_data.get("primary_intent") == "travel_modify"
            and bool(state.get("itinerary") or state.get("human_feedback"))
        )

        if llm_result.success and not lock_rule_modify:
            llm_intent = _to_str(llm_result.data.get("primary_intent"))
            if llm_intent in allowed_intents:
                secondary_intents = llm_result.data.get("secondary_intents", [])
                if not isinstance(secondary_intents, list):
                    secondary_intents = []

                data = {
                    "primary_intent": llm_intent,
                    "secondary_intents": [str(item) for item in secondary_intents],
                    "reason": _to_str(llm_result.data.get("reason")),
                }
                data_source = "llm"

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "data_source": data_source,
                "llm_success": llm_result.success,
                "llm_error": llm_result.error,
                "primary_intent": data.get("primary_intent", "general_chat"),
                "reason": data.get("reason", ""),
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_route_primary_intent_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})
    if not data:
        state["error"] = trace.get("error", "主意图识别失败") if trace else "主意图识别失败"
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["primary_intent"] = data.get("primary_intent", "general_chat")
    state["secondary_intents"] = data.get("secondary_intents", [])
    state["state_snapshot"] = build_state_snapshot(state)
    return state


def check_required_info_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "check_required_info_tool"

    primary_intent = state.get("primary_intent", "general_chat")
    required_fields = _get_required_fields_for_intent(primary_intent)

    input_summary = {
        "primary_intent": primary_intent,
        "required_fields": required_fields,
        "destination": state.get("destination", ""),
    }

    try:
        data = {
            "destination": state.get("destination", ""),
            "departure_city": state.get("departure_city", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
        }
        missing_fields = _get_missing_fields_by_required_fields(data, required_fields)
        human_question, human_options = _build_human_question(missing_fields)

        if primary_intent == "general_chat" and not missing_fields:
            human_question = ""
            human_options = []

        result_data = {
            "required_fields": required_fields,
            "missing_fields": missing_fields,
            "need_human_input": bool(missing_fields),
            "human_question": human_question,
            "human_options": human_options,
        }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "missing_fields": missing_fields,
                "need_human_input": bool(missing_fields),
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

        return {
            "data": result_data,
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
        return {
            "data": {},
            "trace": trace,
        }


def apply_check_required_info_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})
    if not data:
        state["error"] = trace.get("error", "必要信息检查失败") if trace else "必要信息检查失败"
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["missing_fields"] = data.get("missing_fields", [])
    state["need_human_input"] = data.get("need_human_input", False)
    state["human_question"] = data.get("human_question", "")
    state["human_options"] = data.get("human_options", [])
    state["state_snapshot"] = build_state_snapshot(state)
    return state



TASK_TYPE_LABELS = {
    "destination_rag": "检索目的地资料",
    "attraction_recommend": "推荐景点",
    "food_recommend": "推荐美食",
    "transport_suggest": "生成交通建议",
    "budget_estimate": "估算预算",
    "generate_itinerary": "生成分日行程",
    "optimize_itinerary": "优化已有行程",
}


def _build_task_item(
        task_type: str,
        status: str = "pending",
        input_summary: dict[str, Any] | None = None,
        output_summary: dict[str, Any] | None = None,
        error: str = "",
) -> dict[str, Any]:
    return {
        "task_type": task_type,
        "task_label": TASK_TYPE_LABELS.get(task_type, task_type),
        "status": status,
        "input_summary": input_summary or {},
        "output_summary": output_summary or {},
        "error": error,
    }


ALLOWED_TASK_TYPES = set(TASK_TYPE_LABELS.keys())


def _default_task_input_summary(state: TravelAgentState, task_type: str) -> dict[str, Any]:
    if task_type == "destination_rag":
        return {
            "destination": state.get("destination", ""),
            "top_k": state.get("retrieval_config", {}).get("top_k"),
        }

    if task_type in {"attraction_recommend", "food_recommend"}:
        return {
            "destination": state.get("destination", ""),
            "preferences": state.get("preferences", {}),
        }

    if task_type == "transport_suggest":
        return {
            "departure_city": state.get("departure_city", ""),
            "destination": state.get("destination", ""),
        }

    if task_type == "budget_estimate":
        return {
            "destination": state.get("destination", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
        }

    if task_type == "generate_itinerary":
        return {
            "destination": state.get("destination", ""),
            "days": state.get("days"),
            "preferences": state.get("preferences", {}),
            "constraints": state.get("constraints", {}),
        }

    if task_type == "optimize_itinerary":
        return {
            "has_existing_itinerary": bool(state.get("itinerary")),
            "human_feedback": state.get("human_feedback", "") or state.get("message", ""),
        }

    return {}


def _build_tasks_from_task_types(
        state: TravelAgentState,
        task_types: list[str],
) -> list[dict[str, Any]]:
    normalized_tasks: list[dict[str, Any]] = []
    seen: set[str] = set()

    for task_type in task_types:
        if task_type not in ALLOWED_TASK_TYPES or task_type in seen:
            continue

        seen.add(task_type)

        if task_type == "transport_suggest" and not state.get("departure_city"):
            normalized_tasks.append(
                _build_task_item(
                    task_type=task_type,
                    status="skipped",
                    input_summary=_default_task_input_summary(state, task_type),
                    output_summary={
                        "skip_reason": "缺少出发城市，暂不生成城际交通建议",
                    },
                )
            )
            continue

        if task_type == "optimize_itinerary" and not state.get("itinerary"):
            normalized_tasks.extend(_build_travel_planning_tasks(state))
            continue

        normalized_tasks.append(
            _build_task_item(
                task_type=task_type,
                input_summary=_default_task_input_summary(state, task_type),
            )
        )

    return normalized_tasks


def _build_rule_tasks_for_intent(state: TravelAgentState) -> list[dict[str, Any]]:
    primary_intent = state.get("primary_intent", "travel_planning")

    if primary_intent == "travel_planning":
        return _build_travel_planning_tasks(state)

    if primary_intent == "food_recommend":
        return _build_tasks_from_task_types(state, ["destination_rag", "food_recommend"])

    if primary_intent == "budget_check":
        return _build_tasks_from_task_types(state, ["destination_rag", "budget_estimate"])

    if primary_intent == "transport_suggest":
        return _build_tasks_from_task_types(state, ["destination_rag", "transport_suggest"])

    if primary_intent == "travel_qa":
        return _build_tasks_from_task_types(state, ["destination_rag"])

    if primary_intent == "travel_modify":
        if state.get("itinerary"):
            return _build_tasks_from_task_types(state, ["optimize_itinerary", "budget_estimate"])
        return _build_travel_planning_tasks(state)

    return []


def _build_travel_planning_tasks(state: TravelAgentState) -> list[dict[str, Any]]:
    retrieval_config = state.get("retrieval_config", {})

    destination = state.get("destination", "")
    departure_city = state.get("departure_city", "")

    enable_budget_check = retrieval_config.get("enable_budget_check", True)
    enable_transport_suggest = retrieval_config.get("enable_transport_suggest", True)

    task_list: list[dict[str, Any]] = []

    task_list.append(
        _build_task_item(
            task_type="destination_rag",
            input_summary={
                "destination": destination,
                "top_k": retrieval_config.get("top_k"),
            },
        )
    )

    task_list.append(
        _build_task_item(
            task_type="attraction_recommend",
            input_summary={
                "destination": destination,
                "preferences": state.get("preferences", {}),
            },
        )
    )

    task_list.append(
        _build_task_item(
            task_type="food_recommend",
            input_summary={
                "destination": destination,
                "preferences": state.get("preferences", {}),
            },
        )
    )

    if enable_transport_suggest:
        if departure_city:
            task_list.append(
                _build_task_item(
                    task_type="transport_suggest",
                    input_summary={
                        "departure_city": departure_city,
                        "destination": destination,
                    },
                )
            )
        else:
            task_list.append(
                _build_task_item(
                    task_type="transport_suggest",
                    status="skipped",
                    input_summary={
                        "destination": destination,
                    },
                    output_summary={
                        "skip_reason": "缺少出发城市，暂不生成城际交通建议",
                    },
                )
            )

    if enable_budget_check:
        task_list.append(
            _build_task_item(
                task_type="budget_estimate",
                input_summary={
                    "destination": destination,
                    "days": state.get("days"),
                    "travelers": state.get("travelers"),
                    "budget": state.get("budget"),
                },
            )
        )

    task_list.append(
        _build_task_item(
            task_type="generate_itinerary",
            input_summary={
                "destination": destination,
                "days": state.get("days"),
                "preferences": state.get("preferences", {}),
                "constraints": state.get("constraints", {}),
            },
        )
    )

    return task_list


def detect_task_list_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "detect_task_list_tool"

    input_summary = {
        "primary_intent": state.get("primary_intent", "general_chat"),
        "need_human_input": state.get("need_human_input", False),
        "planning_mode": state.get("planning_mode", "standard"),
        "destination": state.get("destination", ""),
    }

    try:
        skipped_reason = ""
        data_source = "rule_fallback"
        llm_error = ""

        if state.get("need_human_input"):
            task_list: list[dict[str, Any]] = []
            skipped_reason = "核心信息缺失，等待用户补充后再进行任务拆解"
        else:
            rule_task_list = _build_rule_tasks_for_intent(state)
            task_list = rule_task_list

            llm_result = call_json_llm(
                system_prompt=TASK_DECOMPOSITION_SYSTEM_PROMPT,
                user_payload=build_task_decomposition_payload(state),
            )
            llm_error = llm_result.error

            if llm_result.success:
                raw_tasks = llm_result.data.get("task_list", [])
                raw_task_types: list[str] = []

                if isinstance(raw_tasks, list):
                    for item in raw_tasks:
                        if isinstance(item, dict):
                            raw_task_types.append(_to_str(item.get("task_type")))
                        elif isinstance(item, str):
                            raw_task_types.append(item)

                llm_task_list = _build_tasks_from_task_types(state, raw_task_types)
                if llm_task_list:
                    task_list = llm_task_list
                    data_source = "llm"

            if state.get("primary_intent") == "travel_modify" and state.get("itinerary"):
                has_optimize_task = any(
                    task.get("task_type") == "optimize_itinerary"
                    for task in task_list
                )
                if not has_optimize_task:
                    task_list = _build_tasks_from_task_types(state, ["optimize_itinerary", "budget_estimate"])
                    data_source = "rule_guardrail"

            if not task_list:
                skipped_reason = f"当前意图 {state.get('primary_intent', 'general_chat')} 暂不需要任务拆解"

        data = {
            "task_list": task_list,
            "current_task_index": 0,
        }

        if not task_list:
            data["skipped_reason"] = skipped_reason or "未生成任务"

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "data_source": data_source,
                "llm_error": llm_error,
                "task_count": len(task_list),
                "task_types": [task.get("task_type") for task in task_list],
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }

def apply_detect_task_list_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})
    if not data:
        state["error"] = trace.get("error", "任务拆解失败") if trace else "任务拆解失败"
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["task_list"] = data.get("task_list", [])
    state["current_task_index"] = data.get("current_task_index", 0)

    state["state_snapshot"] = build_state_snapshot(state)

    return state


def _update_task_status(
        state: TravelAgentState,
        task_type: str,
        status: str,
        output_summary: dict[str, Any] | None = None,
        error: str = "",
) -> None:
    task_list = state.get("task_list", [])

    for task in task_list:
        if task.get("task_type") != task_type:
            continue

        task["status"] = status
        task["output_summary"] = output_summary or {}
        task["error"] = error
        return


def destination_rag_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "destination_rag_tool"

    destination = state.get("destination", "")
    preferences = state.get("preferences", {})
    retrieval_config = state.get("retrieval_config", {})
    top_k = int(retrieval_config.get("top_k", 5))

    input_summary = {
        "destination": destination,
        "preferences": preferences,
        "top_k": top_k,
        "question_text": state.get("message", ""),
    }

    try:
        search_result = search_travel_knowledge(
            destination=destination,
            preferences=preferences,
            top_k=top_k,
            question_text=state.get("message", ""),
        )

        data = {
            "rag_context": search_result.get("rag_context", ""),
            "raw_sources": search_result.get("raw_sources", []),
            "reference_summaries": search_result.get("reference_summaries", []),
            "hit_count": search_result.get("hit_count", 0),
            "query_terms": search_result.get("query_terms", []),
            "query_text": search_result.get("query_text", ""),
            "retrieval_mode": search_result.get("retrieval_mode", "keyword"),
            "configured_retrieval_mode": search_result.get("configured_retrieval_mode", "hybrid"),
            "vector_error": search_result.get("vector_error", ""),
            "index_status": search_result.get("index_status", {}),
            "query_focus": search_result.get("query_focus", "general"),
        }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "hit_count": data["hit_count"],
                "source_count": len(data["raw_sources"]),
                "reference_count": len(data["reference_summaries"]),
                "retrieval_mode": data.get("retrieval_mode", ""),
                "query_focus": search_result.get("query_focus", ""),
                "vector_error": data.get("vector_error", ""),
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_destination_rag_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "目的地资料检索失败") if trace else "目的地资料检索失败"

        _update_task_status(
            state=state,
            task_type="destination_rag",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["rag_context"] = data.get("rag_context", "")
    state["raw_sources"] = data.get("raw_sources", [])
    state["reference_summaries"] = data.get("reference_summaries", [])
    state["rag_query_focus"] = data.get("query_focus", "general")
    state["rag_query_terms"] = data.get("query_terms", [])
    state["rag_query_text"] = data.get("query_text", "")
    state["rag_retrieval_mode"] = data.get("retrieval_mode", "")
    state["rag_configured_retrieval_mode"] = data.get("configured_retrieval_mode", "")
    state["rag_vector_error"] = data.get("vector_error", "")
    state["rag_index_status"] = data.get("index_status", {})

    hit_count = data.get("hit_count", 0)
    state["rag_hit_count"] = hit_count

    if hit_count > 0:
        _update_task_status(
            state=state,
            task_type="destination_rag",
            status="success",
            output_summary={
                "hit_count": hit_count,
                "reference_count": len(state.get("reference_summaries", [])),
                "retrieval_mode": data.get("retrieval_mode", ""),
            },
        )
    else:
        _update_task_status(
            state=state,
            task_type="destination_rag",
            status="skipped",
            output_summary={
                "skip_reason": "本地知识库没有检索到相关资料",
            },
        )

    state["state_snapshot"] = build_state_snapshot(state)

    return state


ATTRACTION_RULES = {
    "杭州": [
        {
            "name": "西湖",
            "category": "自然风景",
            "keywords": ["西湖", "断桥", "白堤", "苏堤", "花港观鱼", "雷峰塔"],
            "reason": "西湖是杭州最核心的旅行区域，周边景点集中，适合轻松游玩、散步和拍照。",
            "suggested_duration": "半天到一天",
            "suitable_for": ["情侣", "自然风景爱好者", "第一次来杭州的游客"],
            "tags": ["nature", "relaxed", "couple"],
        },
        {
            "name": "灵隐寺和飞来峰",
            "category": "文化体验",
            "keywords": ["灵隐寺", "飞来峰", "祈福", "山林"],
            "reason": "灵隐寺和飞来峰偏文化、祈福和山林体验，适合安排半天。",
            "suggested_duration": "半天",
            "suitable_for": ["文化兴趣用户", "喜欢安静体验的用户", "轻徒步用户"],
            "tags": ["culture", "nature", "relaxed"],
        },
        {
            "name": "龙井和茶园",
            "category": "自然与茶文化",
            "keywords": ["龙井", "茶园", "龙井村", "满觉陇", "九溪"],
            "reason": "龙井、茶园和九溪一带适合喜欢自然、茶文化和慢节奏的用户。",
            "suggested_duration": "半天",
            "suitable_for": ["自然风景爱好者", "茶文化兴趣用户", "慢节奏旅行用户"],
            "tags": ["nature", "culture", "relaxed"],
        },
        {
            "name": "运河街区",
            "category": "城市街区",
            "keywords": ["运河", "街区", "本地美食", "轻松活动"],
            "reason": "运河街区适合安排在返程前或轻松半日活动中，适合补充城市生活体验。",
            "suggested_duration": "2 到 4 小时",
            "suitable_for": ["轻松旅行用户", "城市漫步用户", "美食兴趣用户"],
            "tags": ["food", "relaxed", "city_walk"],
        },
    ]
}


def _build_attraction_candidates_from_rag(
        destination: str,
        rag_context: str,
) -> list[dict[str, Any]]:
    rules = ATTRACTION_RULES.get(destination, [])
    candidates: list[dict[str, Any]] = []

    for rule in rules:
        keywords = rule.get("keywords", [])

        matched_keywords = [
            keyword
            for keyword in keywords
            if keyword in rag_context
        ]

        if not matched_keywords:
            continue

        candidates.append(
            {
                "name": rule.get("name", ""),
                "category": rule.get("category", ""),
                "reason": rule.get("reason", ""),
                "suggested_duration": rule.get("suggested_duration", ""),
                "suitable_for": rule.get("suitable_for", []),
                "tags": rule.get("tags", []),
                "matched_keywords": matched_keywords,
                "source": "rag_context",
                "score": len(matched_keywords),
            }
        )

    return candidates


def _rank_attractions_by_preferences(
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
) -> list[dict[str, Any]]:
    interests = preferences.get("interests", [])
    pace = preferences.get("pace", "")
    relationship = preferences.get("relationship", "")

    if not isinstance(interests, list):
        interests = []

    ranked_candidates: list[dict[str, Any]] = []

    for candidate in candidates:
        score = float(candidate.get("score", 0))
        tags = candidate.get("tags", [])

        for interest in interests:
            if interest in tags:
                score += 3

        if pace and pace in tags:
            score += 2

        if relationship and relationship in tags:
            score += 2

        updated_candidate = deepcopy(candidate)
        updated_candidate["score"] = round(score, 2)
        ranked_candidates.append(updated_candidate)

    ranked_candidates.sort(key=lambda item: item.get("score", 0), reverse=True)

    return ranked_candidates


def attraction_recommend_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "attraction_recommend_tool"

    destination = state.get("destination", "")
    preferences = state.get("preferences", {})
    rag_context = state.get("rag_context", "")

    input_summary = {
        "destination": destination,
        "has_rag_context": bool(rag_context),
        "preferences": preferences,
    }

    try:
        if not rag_context:
            data = {
                "candidate_attractions": [],
                "recommend_count": 0,
                "skip_reason": "缺少 rag_context，暂不能基于资料推荐景点",
            }
        else:
            candidates = _build_attraction_candidates_from_rag(
                destination=destination,
                rag_context=rag_context,
            )

            ranked_candidates = _rank_attractions_by_preferences(
                candidates=candidates,
                preferences=preferences,
            )

            data = {
                "candidate_attractions": ranked_candidates,
                "recommend_count": len(ranked_candidates),
                "skip_reason": "",
            }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "recommend_count": data.get("recommend_count", 0),
                "attraction_names": [
                    item.get("name", "")
                    for item in data.get("candidate_attractions", [])
                ],
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_attraction_recommend_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "景点推荐失败") if trace else "景点推荐失败"

        _update_task_status(
            state=state,
            task_type="attraction_recommend",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    candidate_attractions = data.get("candidate_attractions", [])
    state["candidate_attractions"] = candidate_attractions

    if candidate_attractions:
        _update_task_status(
            state=state,
            task_type="attraction_recommend",
            status="success",
            output_summary={
                "recommend_count": len(candidate_attractions),
                "attraction_names": [
                    item.get("name", "")
                    for item in candidate_attractions
                ],
            },
        )
    else:
        _update_task_status(
            state=state,
            task_type="attraction_recommend",
            status="skipped",
            output_summary={
                "skip_reason": data.get(
                    "skip_reason",
                    "没有生成候选景点",
                )
            },
        )

    state["state_snapshot"] = build_state_snapshot(state)

    return state


FOOD_RULES = {
    "杭州": [
        {
            "name": "杭帮菜",
            "category": "本地正餐",
            "keywords": ["杭帮菜", "西湖醋鱼", "东坡肉", "龙井虾仁"],
            "reason": "杭帮菜是第一次到杭州时比较典型的本地正餐选择，适合安排在午餐或晚餐。",
            "meal_type": "lunch_or_dinner",
            "budget_level": "medium",
            "suggestion": "可以选择一顿杭帮菜正餐，重点尝试东坡肉、龙井虾仁等代表菜。",
            "tags": ["food", "local", "classic"],
        },
        {
            "name": "片儿川",
            "category": "本地小吃",
            "keywords": ["片儿川"],
            "reason": "片儿川是杭州常见面食，适合预算有限或想体验本地日常口味时安排。",
            "meal_type": "breakfast_or_lunch",
            "budget_level": "low",
            "suggestion": "可以作为早餐或午餐，和其他小吃组合，控制整体餐饮预算。",
            "tags": ["food", "local", "budget"],
        },
        {
            "name": "葱包桧和定胜糕",
            "category": "本地小吃",
            "keywords": ["葱包桧", "定胜糕", "小吃"],
            "reason": "葱包桧和定胜糕适合作为街区漫步时的补充小吃，不需要单独占用太长时间。",
            "meal_type": "snack",
            "budget_level": "low",
            "suggestion": "适合安排在西湖、运河街区或返程前的轻松时段。",
            "tags": ["food", "snack", "budget", "relaxed"],
        },
        {
            "name": "龙井茶文化体验",
            "category": "茶文化",
            "keywords": ["龙井", "茶文化", "茶园"],
            "reason": "龙井茶文化体验和自然风景结合度高，适合喜欢慢节奏、自然和文化体验的用户。",
            "meal_type": "afternoon",
            "budget_level": "medium",
            "suggestion": "可以和龙井、茶园、九溪方向组合，作为半日慢节奏体验。",
            "tags": ["food", "culture", "nature", "relaxed"],
        },
    ]
}


def _build_food_candidates_from_rag(
        destination: str,
        rag_context: str,
) -> list[dict[str, Any]]:
    rules = FOOD_RULES.get(destination, [])
    candidates: list[dict[str, Any]] = []

    for rule in rules:
        keywords = rule.get("keywords", [])

        matched_keywords = [
            keyword
            for keyword in keywords
            if keyword in rag_context
        ]

        if not matched_keywords:
            continue

        candidates.append(
            {
                "name": rule.get("name", ""),
                "category": rule.get("category", ""),
                "reason": rule.get("reason", ""),
                "meal_type": rule.get("meal_type", ""),
                "budget_level": rule.get("budget_level", ""),
                "suggestion": rule.get("suggestion", ""),
                "tags": rule.get("tags", []),
                "matched_keywords": matched_keywords,
                "source": "rag_context",
                "score": len(matched_keywords),
            }
        )

    return candidates


def _rank_foods_by_preferences(
        candidates: list[dict[str, Any]],
        preferences: dict[str, Any],
        constraints: dict[str, Any],
) -> list[dict[str, Any]]:
    interests = preferences.get("interests", [])
    pace = preferences.get("pace", "")
    cost_sensitive = constraints.get("cost_sensitive", False)

    if not isinstance(interests, list):
        interests = []

    ranked_candidates: list[dict[str, Any]] = []

    for candidate in candidates:
        score = float(candidate.get("score", 0))
        tags = candidate.get("tags", [])
        budget_level = candidate.get("budget_level", "")

        if "food" in interests and "food" in tags:
            score += 4

        if pace and pace in tags:
            score += 2

        if cost_sensitive and budget_level == "low":
            score += 2

        updated_candidate = deepcopy(candidate)
        updated_candidate["score"] = round(score, 2)
        ranked_candidates.append(updated_candidate)

    ranked_candidates.sort(key=lambda item: item.get("score", 0), reverse=True)

    return ranked_candidates


def food_recommend_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "food_recommend_tool"

    destination = state.get("destination", "")
    preferences = state.get("preferences", {})
    constraints = state.get("constraints", {})
    rag_context = state.get("rag_context", "")

    input_summary = {
        "destination": destination,
        "has_rag_context": bool(rag_context),
        "preferences": preferences,
        "constraints": constraints,
    }

    try:
        if not rag_context:
            data = {
                "candidate_foods": [],
                "recommend_count": 0,
                "skip_reason": "缺少 rag_context，暂不能基于资料推荐美食",
            }
        else:
            candidates = _build_food_candidates_from_rag(
                destination=destination,
                rag_context=rag_context,
            )

            ranked_candidates = _rank_foods_by_preferences(
                candidates=candidates,
                preferences=preferences,
                constraints=constraints,
            )

            data = {
                "candidate_foods": ranked_candidates,
                "recommend_count": len(ranked_candidates),
                "skip_reason": "",
            }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "recommend_count": data.get("recommend_count", 0),
                "food_names": [
                    item.get("name", "")
                    for item in data.get("candidate_foods", [])
                ],
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_food_recommend_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "美食推荐失败") if trace else "美食推荐失败"

        _update_task_status(
            state=state,
            task_type="food_recommend",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    candidate_foods = data.get("candidate_foods", [])
    state["candidate_foods"] = candidate_foods

    if candidate_foods:
        _update_task_status(
            state=state,
            task_type="food_recommend",
            status="success",
            output_summary={
                "recommend_count": len(candidate_foods),
                "food_names": [
                    item.get("name", "")
                    for item in candidate_foods
                ],
            },
        )
    else:
        _update_task_status(
            state=state,
            task_type="food_recommend",
            status="skipped",
            output_summary={
                "skip_reason": data.get(
                    "skip_reason",
                    "没有生成候选美食",
                )
            },
        )

    state["state_snapshot"] = build_state_snapshot(state)

    return state

TRANSPORT_RULES = {
    ("上海", "杭州"): {
        "recommended_options": [
            {
                "mode": "高铁",
                "route": "上海虹桥 / 上海站 → 杭州东 / 杭州站",
                "suitable_for": "短途自由行、情侣或家庭出行",
                "reason": "上海到杭州距离较近，高铁通常是时间稳定、换乘成本低的选择。",
                "estimated_duration": "约 1 到 1.5 小时",
                "cost_level": "medium",
            }
        ],
        "arrival_advice": "到达杭州后可优先选择地铁、网约车或步行连接西湖、湖滨、武林等核心区域。",
    },
    ("南京", "杭州"): {
        "recommended_options": [
            {
                "mode": "高铁",
                "route": "南京南 → 杭州东",
                "suitable_for": "华东短途旅行",
                "reason": "南京到杭州跨城距离适中，高铁比自驾更省心。",
                "estimated_duration": "约 1.5 到 2.5 小时",
                "cost_level": "medium",
            }
        ],
        "arrival_advice": "杭州东站换乘地铁较方便，适合先到酒店放行李再进入核心景区。",
    },
}


def _build_city_transport_advice(destination: str, preferences: dict[str, Any]) -> list[dict[str, Any]]:
    pace = preferences.get("pace", "")

    advice = [
        {
            "mode": "地铁 / 公交",
            "use_case": "跨区域移动、往返车站、控制预算",
            "note": "适合预算敏感或不想频繁打车的行程。",
        },
        {
            "mode": "步行",
            "use_case": "西湖、老街、湖滨等景点集中区域",
            "note": "轻松节奏下，步行可以提升体验，但要注意当天体力。",
        },
        {
            "mode": "网约车",
            "use_case": "带行李、晚间返程、跨区域但不想换乘",
            "note": "节假日和景区周边可能排队或堵车，需要预留缓冲时间。",
        },
    ]

    if pace == "relaxed":
        advice.append(
            {
                "mode": "少换乘策略",
                "use_case": "慢节奏旅行",
                "note": f"在{destination}每天尽量只安排 1 到 2 个核心区域，减少路上消耗。",
            }
        )

    return advice


def transport_suggest_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "transport_suggest_tool"

    departure_city = state.get("departure_city", "")
    destination = state.get("destination", "")
    days = state.get("days")
    preferences = state.get("preferences", {})

    input_summary = {
        "departure_city": departure_city,
        "destination": destination,
        "days": days,
    }

    try:
        if not departure_city:
            data = {
                "departure_city": departure_city,
                "destination": destination,
                "recommended_options": [],
                "city_transport": _build_city_transport_advice(destination, preferences),
                "notes": ["缺少出发城市，暂时只给出目的地市内交通建议。"],
                "confidence": "low",
                "uncertainty": "城际交通需要用户补充出发城市后才能更准确建议。",
                "skip_reason": "缺少出发城市",
            }
        else:
            pair_rule = TRANSPORT_RULES.get((departure_city, destination))
            if pair_rule:
                recommended_options = pair_rule["recommended_options"]
                arrival_advice = pair_rule["arrival_advice"]
                confidence = "medium"
            else:
                recommended_options = [
                    {
                        "mode": "高铁 / 飞机 / 长途交通",
                        "route": f"{departure_city} → {destination}",
                        "suitable_for": "需要根据实际距离和出行日期选择",
                        "reason": "当前本地知识库没有该城市对的固定交通规则，建议结合实时车次、航班和预算选择。",
                        "estimated_duration": "待实时查询确认",
                        "cost_level": "unknown",
                    }
                ]
                arrival_advice = f"到达{destination}后，优先根据住宿位置选择地铁、公交、步行或网约车。"
                confidence = "low"

            data = {
                "departure_city": departure_city,
                "destination": destination,
                "recommended_options": recommended_options,
                "arrival_advice": arrival_advice,
                "city_transport": _build_city_transport_advice(destination, preferences),
                "notes": [
                    "交通建议不包含实时车次、航班、余票和价格。",
                    "出行前需要在官方购票平台或地图工具中再次确认。",
                ],
                "confidence": confidence,
                "uncertainty": "实时班次、票价和拥堵情况变化较快，需要出行前确认。",
                "skip_reason": "",
            }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "option_count": len(data.get("recommended_options", [])),
                "confidence": data.get("confidence", ""),
                "skip_reason": data.get("skip_reason", ""),
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_transport_suggest_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "交通建议生成失败") if trace else "交通建议生成失败"

        _update_task_status(
            state=state,
            task_type="transport_suggest",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["transport_result"] = data

    if data.get("skip_reason"):
        _update_task_status(
            state=state,
            task_type="transport_suggest",
            status="skipped",
            output_summary={
                "skip_reason": data.get("skip_reason"),
                "city_transport_count": len(data.get("city_transport", [])),
            },
        )
    else:
        _update_task_status(
            state=state,
            task_type="transport_suggest",
            status="success",
            output_summary={
                "option_count": len(data.get("recommended_options", [])),
                "confidence": data.get("confidence", ""),
            },
        )

    state["state_snapshot"] = build_state_snapshot(state)

    return state


BUDGET_RULES = {
    "杭州": {
        "hotel_per_room_per_night": 350,
        "meal_per_person_per_day": 110,
        "city_transport_per_person_per_day": 35,
        "ticket_per_person_per_day": 60,
        "other_per_person_per_day": 30,
        "buffer_rate": 0.1,
    }
}


DEFAULT_BUDGET_RULE = {
    "hotel_per_room_per_night": 320,
    "meal_per_person_per_day": 100,
    "city_transport_per_person_per_day": 35,
    "ticket_per_person_per_day": 50,
    "other_per_person_per_day": 30,
    "buffer_rate": 0.1,
}


def _to_positive_int(value: Any, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default

    if number <= 0:
        return default

    return number


def _to_positive_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default

    if number <= 0:
        return default

    return number


def _adjust_budget_rule_by_context(
        base_rule: dict[str, Any],
        preferences: dict[str, Any],
        constraints: dict[str, Any],
        candidate_foods: list[dict[str, Any]],
) -> dict[str, Any]:
    rule = deepcopy(base_rule)

    pace = preferences.get("pace", "")
    cost_sensitive = constraints.get("cost_sensitive", False)

    low_budget_food_count = len(
        [
            food
            for food in candidate_foods
            if food.get("budget_level") == "low"
        ]
    )

    if pace == "relaxed":
        rule["city_transport_per_person_per_day"] = round(
            rule["city_transport_per_person_per_day"] * 0.9,
            2,
            )

    if cost_sensitive:
        rule["hotel_per_room_per_night"] = round(
            rule["hotel_per_room_per_night"] * 0.85,
            2,
            )
        rule["meal_per_person_per_day"] = round(
            rule["meal_per_person_per_day"] * 0.85,
            2,
            )

    if low_budget_food_count >= 2:
        rule["meal_per_person_per_day"] = round(
            rule["meal_per_person_per_day"] * 0.9,
            2,
            )

    return rule


def _build_budget_breakdown(
        destination: str,
        days: int,
        travelers: int,
        budget: float,
        preferences: dict[str, Any],
        constraints: dict[str, Any],
        candidate_attractions: list[dict[str, Any]],
        candidate_foods: list[dict[str, Any]],
) -> dict[str, Any]:
    base_rule = BUDGET_RULES.get(destination, DEFAULT_BUDGET_RULE)

    rule = _adjust_budget_rule_by_context(
        base_rule=base_rule,
        preferences=preferences,
        constraints=constraints,
        candidate_foods=candidate_foods,
    )

    nights = max(days - 1, 1)
    rooms = max(1, (travelers + 1) // 2)

    accommodation_cost = rooms * nights * rule["hotel_per_room_per_night"]
    food_cost = travelers * days * rule["meal_per_person_per_day"]
    city_transport_cost = travelers * days * rule["city_transport_per_person_per_day"]

    attraction_count = len(candidate_attractions)
    if attraction_count >= 3:
        ticket_multiplier = 1.0
    elif attraction_count == 0:
        ticket_multiplier = 0.6
    else:
        ticket_multiplier = 0.8

    attraction_ticket_cost = (
            travelers
            * days
            * rule["ticket_per_person_per_day"]
            * ticket_multiplier
    )

    other_cost = travelers * days * rule["other_per_person_per_day"]

    subtotal = (
            accommodation_cost
            + food_cost
            + city_transport_cost
            + attraction_ticket_cost
            + other_cost
    )

    buffer_cost = subtotal * rule["buffer_rate"]
    estimated_total = subtotal + buffer_cost

    remaining_budget = budget - estimated_total

    return {
        "estimated_total": round(estimated_total, 2),
        "user_budget": round(budget, 2),
        "remaining_budget": round(remaining_budget, 2),
        "currency": "CNY",
        "assumptions": {
            "destination": destination,
            "days": days,
            "nights": nights,
            "travelers": travelers,
            "rooms": rooms,
            "hotel_per_room_per_night": rule["hotel_per_room_per_night"],
            "meal_per_person_per_day": rule["meal_per_person_per_day"],
            "city_transport_per_person_per_day": rule["city_transport_per_person_per_day"],
            "ticket_per_person_per_day": rule["ticket_per_person_per_day"],
            "other_per_person_per_day": rule["other_per_person_per_day"],
            "buffer_rate": rule["buffer_rate"],
        },
        "breakdown": {
            "accommodation": round(accommodation_cost, 2),
            "food": round(food_cost, 2),
            "city_transport": round(city_transport_cost, 2),
            "attraction_tickets": round(attraction_ticket_cost, 2),
            "other": round(other_cost, 2),
            "buffer": round(buffer_cost, 2),
        },
    }


def _judge_budget_status(
        estimated_total: float,
        user_budget: float,
) -> str:
    if user_budget <= 0:
        return "unknown"

    if estimated_total <= user_budget:
        return "within_budget"

    if estimated_total <= user_budget * 1.15:
        return "slightly_over_budget"

    return "over_budget"


def _build_budget_advice(
        status: str,
        remaining_budget: float,
        breakdown: dict[str, Any],
) -> list[str]:
    advice: list[str] = []

    if status == "within_budget":
        advice.append("当前预算整体可行，建议保留一部分机动资金应对临时交通、排队替代方案或加餐。")

        if remaining_budget < 300:
            advice.append("虽然总额在预算内，但剩余空间不多，住宿和正餐不宜再明显升级。")

    elif status == "slightly_over_budget":
        advice.append("当前估算略超预算，可以通过降低住宿标准、增加小吃简餐比例来压缩开销。")
        advice.append("建议优先保留核心景点体验，减少高价正餐或临时打车频率。")

    elif status == "over_budget":
        advice.append("当前预算压力较大，建议减少高价住宿、控制正餐数量，并优先选择免费或低门票景点。")
        advice.append("如果不想降低体验，可以考虑提高总预算或缩短旅行天数。")

    else:
        advice.append("当前缺少有效预算，暂时只能给出费用结构，不能判断是否超支。")

    largest_category = max(
        breakdown.items(),
        key=lambda item: item[1],
    )[0]

    if largest_category == "accommodation":
        advice.append("住宿是当前最大开销项，若要压缩预算，优先从酒店价格或住宿区域入手。")
    elif largest_category == "food":
        advice.append("餐饮是当前主要开销之一，可以采用一顿正餐搭配小吃简餐的方式控制预算。")
    elif largest_category == "attraction_tickets":
        advice.append("门票开销较明显，可以增加西湖、街区漫步等低成本体验。")

    return advice


def budget_estimate_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "budget_estimate_tool"

    destination = state.get("destination", "")
    days = _to_positive_int(state.get("days"), 1)
    travelers = _to_positive_int(state.get("travelers"), 1)
    budget = _to_positive_float(state.get("budget"), 0.0)

    preferences = state.get("preferences", {})
    constraints = state.get("constraints", {})
    candidate_attractions = state.get("candidate_attractions", [])
    candidate_foods = state.get("candidate_foods", [])

    input_summary = {
        "destination": destination,
        "days": days,
        "travelers": travelers,
        "budget": budget,
        "attraction_count": len(candidate_attractions),
        "food_count": len(candidate_foods),
    }

    try:
        breakdown_result = _build_budget_breakdown(
            destination=destination,
            days=days,
            travelers=travelers,
            budget=budget,
            preferences=preferences,
            constraints=constraints,
            candidate_attractions=candidate_attractions,
            candidate_foods=candidate_foods,
        )

        estimated_total = breakdown_result["estimated_total"]
        user_budget = breakdown_result["user_budget"]
        remaining_budget = breakdown_result["remaining_budget"]

        budget_status = _judge_budget_status(
            estimated_total=estimated_total,
            user_budget=user_budget,
        )

        advice = _build_budget_advice(
            status=budget_status,
            remaining_budget=remaining_budget,
            breakdown=breakdown_result["breakdown"],
        )

        data = {
            **breakdown_result,
            "status": budget_status,
            "advice": advice,
            "confidence": "medium",
            "note": "当前预算估算基于本地规则和候选景点/美食信息，不包含实时酒店、车票和门票价格。",
        }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "estimated_total": estimated_total,
                "user_budget": user_budget,
                "remaining_budget": remaining_budget,
                "status": budget_status,
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_budget_estimate_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "预算估算失败") if trace else "预算估算失败"

        _update_task_status(
            state=state,
            task_type="budget_estimate",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["budget_result"] = data

    _update_task_status(
        state=state,
        task_type="budget_estimate",
        status="success",
        output_summary={
            "estimated_total": data.get("estimated_total"),
            "user_budget": data.get("user_budget"),
            "remaining_budget": data.get("remaining_budget"),
            "status": data.get("status"),
        },
    )

    state["state_snapshot"] = build_state_snapshot(state)

    return state
def _get_item_by_index(items: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if not items:
        return {}

    return items[index % len(items)]


def _build_activity_block(
        title: str,
        attraction: dict[str, Any],
        fallback_description: str,
) -> dict[str, Any]:
    if not attraction:
        return {
            "title": title,
            "name": "自由活动",
            "description": fallback_description,
            "suggested_duration": "2 到 3 小时",
            "source": "fallback",
        }

    return {
        "title": title,
        "name": attraction.get("name", "未命名景点"),
        "description": attraction.get("reason", ""),
        "suggested_duration": attraction.get("suggested_duration", ""),
        "category": attraction.get("category", ""),
        "tags": attraction.get("tags", []),
        "source": attraction.get("source", "candidate_attractions"),
    }


def _build_meal_plan(
        day_index: int,
        candidate_foods: list[dict[str, Any]],
) -> dict[str, Any]:
    if not candidate_foods:
        return {
            "breakfast": "自行选择酒店周边早餐或本地小吃",
            "lunch": "选择目的地区域附近的简餐",
            "dinner": "根据当天体力选择正餐或轻食",
            "source": "fallback",
        }

    breakfast_food = _get_item_by_index(candidate_foods, day_index)
    lunch_food = _get_item_by_index(candidate_foods, day_index + 1)
    dinner_food = _get_item_by_index(candidate_foods, day_index + 2)

    return {
        "breakfast": breakfast_food.get("name", "本地早餐"),
        "lunch": lunch_food.get("name", "本地午餐"),
        "dinner": dinner_food.get("name", "本地晚餐"),
        "suggestion": dinner_food.get("suggestion", ""),
        "source": "candidate_foods",
    }


def _estimate_daily_budget(
        budget_result: dict[str, Any],
        days: int,
) -> dict[str, Any]:
    if not budget_result:
        return {
            "estimated_total": None,
            "estimated_daily_average": None,
            "currency": "CNY",
            "note": "当前没有预算估算结果，暂不提供每日预算参考。",
        }

    estimated_total = budget_result.get("estimated_total")
    currency = budget_result.get("currency", "CNY")

    if not isinstance(estimated_total, (int, float)) or days <= 0:
        return {
            "estimated_total": estimated_total,
            "estimated_daily_average": None,
            "currency": currency,
            "note": "预算结果格式不完整，暂不提供每日均摊。",
        }

    return {
        "estimated_total": round(float(estimated_total), 2),
        "estimated_daily_average": round(float(estimated_total) / days, 2),
        "currency": currency,
        "status": budget_result.get("status", ""),
    }


def _build_day_theme(
        day_number: int,
        days: int,
        preferences: dict[str, Any],
) -> str:
    pace = preferences.get("pace", "")

    if day_number == 1:
        return "抵达适应与核心区域体验"

    if day_number == days:
        return "轻松收尾与返程前活动"

    if pace == "relaxed":
        return "慢节奏深度体验"

    return "重点景点组合体验"


def _build_daily_plan(
        day_number: int,
        days: int,
        destination: str,
        candidate_attractions: list[dict[str, Any]],
        candidate_foods: list[dict[str, Any]],
        budget_result: dict[str, Any],
        preferences: dict[str, Any],
        constraints: dict[str, Any],
) -> dict[str, Any]:
    day_index = day_number - 1

    morning_attraction = _get_item_by_index(candidate_attractions, day_index)
    afternoon_attraction = _get_item_by_index(candidate_attractions, day_index + 1)

    avoid_early_start = constraints.get("avoid_early_start", False)

    if avoid_early_start:
        morning_title = "上午 / 中午：稍晚出发"
        morning_fallback = f"在{destination}选择酒店周边或核心区域进行轻松活动，避免过早出门。"
    else:
        morning_title = "上午：核心体验"
        morning_fallback = f"在{destination}选择一个核心区域进行轻松游览。"

    afternoon_title = "下午：补充体验"
    afternoon_fallback = f"继续在{destination}安排轻松活动，减少跨区域移动。"

    evening_description = "晚上根据体力选择散步、简餐或回酒店休息。"
    if preferences.get("relationship") == "couple":
        evening_description = "晚上适合安排轻松散步、拍照或选择氛围较好的晚餐。"

    daily_budget = _estimate_daily_budget(
        budget_result=budget_result,
        days=days,
    )

    return {
        "day": day_number,
        "title": f"{destination}第 {day_number} 天",
        "theme": _build_day_theme(
            day_number=day_number,
            days=days,
            preferences=preferences,
        ),
        "morning": _build_activity_block(
            title=morning_title,
            attraction=morning_attraction,
            fallback_description=morning_fallback,
        ),
        "afternoon": _build_activity_block(
            title=afternoon_title,
            attraction=afternoon_attraction,
            fallback_description=afternoon_fallback,
        ),
        "evening": {
            "title": "晚上：轻松收尾",
            "description": evening_description,
        },
        "meals": _build_meal_plan(
            day_index=day_index,
            candidate_foods=candidate_foods,
        ),
        "budget_reference": daily_budget,
        "notes": [
            "当前行程是规则生成的草案，后续可接入 LLM 做自然语言润色和冲突检查。",
            "开放时间、实时票价和交通班次需要出行前再次确认。",
        ],
    }


def _build_itinerary_summary(
        destination: str,
        days: int,
        travelers: int,
        candidate_attractions: list[dict[str, Any]],
        candidate_foods: list[dict[str, Any]],
        budget_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "destination": destination,
        "days": days,
        "travelers": travelers,
        "attraction_count": len(candidate_attractions),
        "food_count": len(candidate_foods),
        "budget_status": budget_result.get("status", ""),
        "estimated_total": budget_result.get("estimated_total"),
        "remaining_budget": budget_result.get("remaining_budget"),
    }


def generate_itinerary_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "generate_itinerary_tool"

    destination = state.get("destination", "")
    days = _to_positive_int(state.get("days"), 1)
    travelers = _to_positive_int(state.get("travelers"), 1)

    preferences = state.get("preferences", {})
    constraints = state.get("constraints", {})
    candidate_attractions = state.get("candidate_attractions", [])
    candidate_foods = state.get("candidate_foods", [])
    budget_result = state.get("budget_result", {})

    input_summary = {
        "destination": destination,
        "days": days,
        "travelers": travelers,
        "attraction_count": len(candidate_attractions),
        "food_count": len(candidate_foods),
        "has_budget_result": bool(budget_result),
    }

    try:
        daily_plans = [
            _build_daily_plan(
                day_number=day_number,
                days=days,
                destination=destination,
                candidate_attractions=candidate_attractions,
                candidate_foods=candidate_foods,
                budget_result=budget_result,
                preferences=preferences,
                constraints=constraints,
            )
            for day_number in range(1, days + 1)
        ]

        warnings: list[str] = []

        if not candidate_attractions:
            warnings.append("当前没有候选景点，行程中的活动安排会偏通用。")

        if not candidate_foods:
            warnings.append("当前没有候选美食，餐饮安排会偏通用。")

        if not budget_result:
            warnings.append("当前没有预算估算结果，行程不包含可靠预算参考。")

        data = {
            "destination": destination,
            "days": days,
            "total_days": days,
            "travelers": travelers,
            "summary": _build_itinerary_summary(
                destination=destination,
                days=days,
                travelers=travelers,
                candidate_attractions=candidate_attractions,
                candidate_foods=candidate_foods,
                budget_result=budget_result,
            ),
            "daily_plans": daily_plans,
            "warnings": warnings,
            "generation_method": "rule_based_mvp",
            "note": "当前为规则生成的分日行程草案，后续可接入 LLM 进行更自然的路线衔接、时间优化和冲突检查。",
        }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "day_count": len(daily_plans),
                "warning_count": len(warnings),
                "generation_method": data["generation_method"],
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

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

        return {
            "data": {},
            "trace": trace,
        }


def apply_generate_itinerary_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "分日行程生成失败") if trace else "分日行程生成失败"

        _update_task_status(
            state=state,
            task_type="generate_itinerary",
            status="failed",
            output_summary={},
            error=error,
        )

        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["itinerary"] = data

    _update_task_status(
        state=state,
        task_type="generate_itinerary",
        status="success",
        output_summary={
            "day_count": len(data.get("daily_plans", [])),
            "warning_count": len(data.get("warnings", [])),
            "generation_method": data.get("generation_method", ""),
        },
    )

    state["final_answer"] = "已生成分日行程草案。"
    state["state_snapshot"] = build_state_snapshot(state)

    return state


def _classify_optimization_action(feedback: str) -> str:
    """把用户反馈收敛为后端能执行的优化动作。"""

    feedback = feedback or ""

    if any(keyword in feedback for keyword in ["接受", "超预算", "保证体验", "体验优先"]):
        return "accept_over_budget"

    if any(keyword in feedback for keyword in ["缩短", "少一天", "减少天数"]):
        return "shorten_trip"

    if any(keyword in feedback for keyword in ["提高预算", "提高总预算", "加预算", "预算加"]):
        return "increase_budget"

    if any(keyword in feedback for keyword in ["减少景点", "降低强度", "轻松", "别太赶", "太赶"]):
        return "reduce_intensity"

    if any(keyword in feedback for keyword in ["压缩", "保持原预算", "省钱", "便宜", "降低", "控制预算"]):
        return "compress_budget"

    return "general_modify"


def _append_unique_note(notes: list[str], note: str) -> list[str]:
    if note not in notes:
        notes.append(note)
    return notes


def _optimize_daily_plan(
        daily_plan: dict[str, Any],
        action: str,
        feedback: str,
) -> dict[str, Any]:
    plan = deepcopy(daily_plan)
    notes = plan.get("notes", [])
    if not isinstance(notes, list):
        notes = []

    if action == "compress_budget":
        notes = _append_unique_note(
            notes,
            "已根据用户反馈加入预算压缩策略：优先选择公共交通、小吃简餐和低门票/免费体验。",
        )
        plan["budget_strategy"] = "cost_saving"
        meals = plan.get("meals", [])
        if isinstance(meals, list):
            for meal in meals:
                if isinstance(meal, dict):
                    meal["cost_hint"] = "优先选择小吃、简餐或本地平价餐馆。"

    elif action == "reduce_intensity":
        notes = _append_unique_note(
            notes,
            "已根据用户反馈降低行程强度：减少跨区域移动，保留更多休息和自由调整时间。",
        )
        plan["pace_strategy"] = "relaxed"
        afternoon = plan.get("afternoon", {})
        if isinstance(afternoon, dict):
            afternoon["title"] = "下午：轻量体验或休息"
            afternoon["description"] = (
                afternoon.get("description", "")
                + " 建议根据体力保留弹性，不必强行打卡。"
            ).strip()

    elif action == "accept_over_budget":
        notes = _append_unique_note(
            notes,
            "用户已选择接受适度超预算，本轮优先保留体验完整性。",
        )
        plan["budget_strategy"] = "experience_first"

    elif action == "general_modify":
        notes = _append_unique_note(
            notes,
            f"用户反馈：{feedback}。当前先记录为行程调整约束，后续可接入 LLM 做更精细重排。",
        )

    plan["notes"] = notes
    return plan


def _truncate_itinerary_days(
        itinerary: dict[str, Any],
        target_days: int,
) -> dict[str, Any]:
    updated = deepcopy(itinerary)
    daily_plans = updated.get("daily_plans", [])
    if isinstance(daily_plans, list):
        updated["daily_plans"] = daily_plans[:target_days]

    updated["days"] = target_days
    updated["total_days"] = target_days
    summary = updated.get("summary", {})
    if isinstance(summary, dict):
        summary["days"] = target_days
        summary["total_days"] = target_days
        updated["summary"] = summary

    warnings = updated.get("warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    warnings = _append_unique_note(
        warnings,
        "已根据用户反馈缩短旅行天数，部分景点和餐饮安排需要重新取舍。",
    )
    updated["warnings"] = warnings
    return updated


def optimize_itinerary_tool(state: TravelAgentState) -> dict[str, Any]:
    start_time = perf_counter()
    tool_name = "optimize_itinerary_tool"

    existing_itinerary = state.get("itinerary", {})
    feedback = (state.get("human_feedback") or state.get("message") or "").strip()
    action = _classify_optimization_action(feedback)
    current_days = _to_positive_int(state.get("days"), 1)

    input_summary = {
        "has_existing_itinerary": bool(existing_itinerary),
        "feedback": feedback,
        "action": action,
        "current_days": current_days,
    }

    try:
        if not existing_itinerary:
            raise ValueError("缺少已有 itinerary，无法执行行程优化")

        updated_itinerary = deepcopy(existing_itinerary)
        state_updates: dict[str, Any] = {}
        updated_constraints = deepcopy(state.get("constraints", {}))
        modifications: list[dict[str, Any]] = []

        if action == "compress_budget":
            updated_constraints["cost_sensitive"] = True
            modifications.append({
                "type": "budget_strategy",
                "description": "优先压缩住宿、餐饮和市内交通成本，保留核心体验。",
            })

        elif action == "reduce_intensity":
            updated_constraints["reduce_intensity"] = True
            modifications.append({
                "type": "pace_strategy",
                "description": "降低行程强度，减少跨区域移动和连续打卡。",
            })

        elif action == "accept_over_budget":
            updated_constraints["accept_over_budget"] = True
            modifications.append({
                "type": "budget_resolution",
                "description": "用户接受适度超预算，本轮不再因同一预算冲突继续追问。",
            })

        elif action == "increase_budget":
            modifications.append({
                "type": "budget_resolution",
                "description": "用户倾向提高预算；如果输入中包含明确金额，信息抽取节点会同步更新 budget。",
            })

        elif action == "shorten_trip":
            explicit_days = _extract_days_from_text(feedback)
            target_days = explicit_days or max(1, current_days - 1)
            updated_itinerary = _truncate_itinerary_days(updated_itinerary, target_days)
            state_updates["days"] = target_days
            modifications.append({
                "type": "duration_change",
                "description": f"已将行程天数调整为 {target_days} 天。",
            })

        else:
            modifications.append({
                "type": "general_feedback",
                "description": "已记录用户反馈，当前以规则方式做轻量优化。",
            })

        daily_plans = updated_itinerary.get("daily_plans", [])
        if isinstance(daily_plans, list):
            updated_itinerary["daily_plans"] = [
                _optimize_daily_plan(
                    daily_plan=plan,
                    action=action,
                    feedback=feedback,
                ) if isinstance(plan, dict) else plan
                for plan in daily_plans
            ]

        warnings = updated_itinerary.get("warnings", [])
        if not isinstance(warnings, list):
            warnings = []
        warnings = _append_unique_note(
            warnings,
            "当前优化为规则版 MVP：可以处理预算压缩、节奏降低、接受超预算和缩短天数；更细的路线重排后续交给 LLM 优化。",
        )
        updated_itinerary["warnings"] = warnings
        updated_itinerary["generation_method"] = "rule_based_optimized"
        updated_itinerary["optimization"] = {
            "feedback": feedback,
            "action": action,
            "modifications": modifications,
        }

        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
        trace = build_tool_call_trace(
            tool_name=tool_name,
            input_summary=input_summary,
            output_summary={
                "action": action,
                "modification_count": len(modifications),
                "day_count": len(updated_itinerary.get("daily_plans", [])),
            },
            success=True,
            elapsed_ms=elapsed_ms,
            error="",
        )

        return {
            "data": {
                "updated_itinerary": updated_itinerary,
                "updated_constraints": updated_constraints,
                "state_updates": state_updates,
                "optimization_action": action,
                "modifications": modifications,
                "human_feedback": feedback,
            },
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

        return {
            "data": {},
            "trace": trace,
        }


def apply_optimize_itinerary_result(
        state: TravelAgentState,
        tool_result: dict[str, Any],
) -> TravelAgentState:
    trace = tool_result.get("trace")
    if trace:
        state.setdefault("tool_calls", []).append(trace)

    data = tool_result.get("data", {})

    if not data:
        error = trace.get("error", "行程优化失败") if trace else "行程优化失败"
        _update_task_status(
            state=state,
            task_type="optimize_itinerary",
            status="failed",
            output_summary={},
            error=error,
        )
        state["error"] = error
        state["state_snapshot"] = build_state_snapshot(state)
        return state

    state["itinerary"] = data.get("updated_itinerary", state.get("itinerary", {}))
    state["constraints"] = data.get("updated_constraints", state.get("constraints", {}))
    state["human_feedback"] = data.get("human_feedback", state.get("human_feedback", ""))

    for field_name, value in data.get("state_updates", {}).items():
        if field_name in {"days", "budget", "travelers", "destination", "departure_city"}:
            state[field_name] = value  # type: ignore[literal-required]

    _update_task_status(
        state=state,
        task_type="optimize_itinerary",
        status="success",
        output_summary={
            "optimization_action": data.get("optimization_action", ""),
            "modification_count": len(data.get("modifications", [])),
        },
    )

    # 优化工具已消化上一轮人机反馈，后续是否还需要确认交给冲突检查节点重新判断。
    state["need_human_input"] = False
    state["human_question"] = ""
    state["human_options"] = []
    state["final_answer"] = "已根据你的反馈优化行程草案。"
    state["state_snapshot"] = build_state_snapshot(state)
    return state

