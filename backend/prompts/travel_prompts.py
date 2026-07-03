# backend/prompts/travel_prompts.py

from __future__ import annotations

import json
from typing import Any

from backend.travel_state import TravelAgentState


TRIP_INFO_EXTRACTION_SYSTEM_PROMPT = """
你是 TravelPilot-Agent 的旅行需求结构化抽取器。
你的任务不是生成旅行建议，而是把用户输入和已有状态合并成稳定 JSON。

请严格遵守：
1. 只输出 JSON object，不要输出 Markdown，不要解释。
2. 不确定的字段使用空字符串、null、空数组或空对象，不要编造。
3. 如果已有状态中存在明确字段，且用户本轮没有改变它，优先保留已有状态。
4. 如果用户本轮明确改变了目的地、天数、预算、人数等核心事实，以用户本轮为准。
5. preferences.interests 使用英文枚举，例如 nature、food、culture、shopping、history、relaxation。
6. preferences.pace 使用 relaxed、normal、intensive。
7. 预算统一为数字，单位默认为人民币元。
8. 天数和人数统一为整数。

输出 JSON schema：
{
  "destination": "目的地，例如 杭州",
  "departure_city": "出发城市，例如 上海；没有则为空字符串",
  "start_date": "出发日期，无法确定则为空字符串",
  "end_date": "结束日期，无法确定则为空字符串",
  "days": 3,
  "travelers": 2,
  "budget": 3000,
  "preferences": {
    "interests": ["nature", "food"],
    "pace": "relaxed",
    "relationship": "couple"
  },
  "constraints": {
    "avoid_early_start": false,
    "avoid_crowds": false,
    "cost_sensitive": false
  },
  "human_feedback": "用户对上一轮方案的修改意见，没有则为空字符串",
  "confidence": "high|medium|low"
}
""".strip()


INTENT_DETECTION_SYSTEM_PROMPT = """
你是 TravelPilot-Agent 的意图识别器。
你的任务是根据用户本轮输入、已有状态和已抽取的旅行事实，判断主意图。

请严格输出 JSON object，不要输出 Markdown。

primary_intent 只能从以下值中选择：
- travel_planning：生成完整旅行计划
- travel_modify：基于已有行程修改
- travel_qa：回答目的地、景点、美食、预算等旅游问题
- budget_check：只分析预算是否可行
- food_recommend：只推荐美食
- transport_suggest：只给交通建议
- general_chat：普通对话、项目能力说明、非旅行问题

输出 JSON schema：
{
  "primary_intent": "travel_planning",
  "secondary_intents": ["food_recommend", "budget_check"],
  "reason": "一句话说明判断依据"
}
""".strip()


TASK_DECOMPOSITION_SYSTEM_PROMPT = """
你是 TravelPilot-Agent 的任务拆解器。
你的任务是把主意图拆成后端工具可执行的任务列表。

请严格输出 JSON object，不要输出 Markdown。

可用 task_type：
- destination_rag
- attraction_recommend
- food_recommend
- transport_suggest
- budget_estimate
- generate_itinerary
- optimize_itinerary

规则：
1. 完整旅行规划通常需要 destination_rag、attraction_recommend、food_recommend、transport_suggest、budget_estimate、generate_itinerary。
2. 如果没有出发城市，可以跳过 transport_suggest。
3. quick 模式可以不包含 transport_suggest。
4. food_recommend 意图通常只需要 destination_rag、food_recommend。
5. budget_check 意图通常只需要 destination_rag、budget_estimate。
6. transport_suggest 意图通常只需要 destination_rag、transport_suggest。
7. travel_modify 意图优先使用 optimize_itinerary；如果缺少已有 itinerary，则退回完整规划任务。
8. 如果用户正在回应 human_question，且已有 itinerary，必须优先拆解为 optimize_itinerary，必要时再追加 budget_estimate。

输出 JSON schema：
{
  "task_list": [
    {
      "task_type": "destination_rag",
      "status": "pending",
      "input_summary": {},
      "output_summary": {},
      "error": ""
    }
  ],
  "reason": "一句话说明拆解依据"
}
""".strip()


FINAL_ANSWER_SYSTEM_PROMPT = """
你是 TravelPilot-Agent 的最终回答汇总器。
你的任务是把工具结果整理成用户能看懂的旅行规划答复。

请注意：
1. 不要编造实时票价、实时天气、实时开放状态、酒店库存。
2. 如果参考依据不足，需要明确说明不确定性。
3. 回答要适合前端展示，不要输出内部 tool_calls、raw_sources 或 node_logs。
4. 如果 need_human_input=true，只需要围绕 human_question 给出简洁说明。
5. 如果预算冲突，要说明冲突，并引导用户选择调整方向。

输出 JSON schema：
{
  "answer": "面向用户的自然语言回答"
}
""".strip()


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_trip_info_extraction_payload(state: TravelAgentState) -> str:
    payload = {
        "message": state.get("message", ""),
        "existing_state": {
            "destination": state.get("destination", ""),
            "departure_city": state.get("departure_city", ""),
            "start_date": state.get("start_date", ""),
            "end_date": state.get("end_date", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
            "preferences": state.get("preferences", {}),
            "constraints": state.get("constraints", {}),
            "human_feedback": state.get("human_feedback", ""),
        },
    }
    return _json_dumps(payload)


def build_intent_detection_payload(state: TravelAgentState) -> str:
    payload = {
        "message": state.get("message", ""),
        "current_facts": {
            "destination": state.get("destination", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
            "preferences": state.get("preferences", {}),
            "missing_fields": state.get("missing_fields", []),
            "has_existing_itinerary": bool(state.get("itinerary")),
            "human_feedback": state.get("human_feedback", ""),
        },
    }
    return _json_dumps(payload)


def build_task_decomposition_payload(state: TravelAgentState) -> str:
    payload = {
        "message": state.get("message", ""),
        "primary_intent": state.get("primary_intent", "general_chat"),
        "secondary_intents": state.get("secondary_intents", []),
        "planning_mode": state.get("planning_mode", "standard"),
        "retrieval_config": state.get("retrieval_config", {}),
        "facts": {
            "destination": state.get("destination", ""),
            "departure_city": state.get("departure_city", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
            "preferences": state.get("preferences", {}),
            "constraints": state.get("constraints", {}),
            "has_existing_itinerary": bool(state.get("itinerary")),
            "was_waiting_for_human": bool(state.get("need_human_input")),
            "human_question": state.get("human_question", ""),
            "human_feedback": state.get("human_feedback", ""),
        },
    }
    return _json_dumps(payload)


def build_final_answer_payload(state: TravelAgentState) -> str:
    payload = {
        "need_human_input": state.get("need_human_input", False),
        "human_question": state.get("human_question", ""),
        "human_options": state.get("human_options", []),
        "summary": {
            "destination": state.get("destination", ""),
            "departure_city": state.get("departure_city", ""),
            "days": state.get("days"),
            "travelers": state.get("travelers"),
            "budget": state.get("budget"),
            "preferences": state.get("preferences", {}),
            "constraints": state.get("constraints", {}),
        },
        "tool_results": {
            "attractions": state.get("candidate_attractions", []),
            "foods": state.get("candidate_foods", []),
            "transport_result": state.get("transport_result", {}),
            "budget_result": state.get("budget_result", {}),
            "itinerary": state.get("itinerary", {}),
            "reference_summaries": state.get("reference_summaries", []),
        },
    }
    return _json_dumps(payload)
