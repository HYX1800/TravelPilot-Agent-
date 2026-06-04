from typing import Any  # Any 表示任意类型，适合描述灵活的字典结构

from fastapi import FastAPI  # FastAPI 是后端 Web 框架
from pydantic import BaseModel, Field  # BaseModel 用于定义请求体和响应体


app = FastAPI(
    title="TravelPilot-Agent API",  # API 标题
    description="基于 RAG 与多级路由 Agent 的智能旅行规划助手",  # API 描述
    version="0.1.0",  # 当前版本
)


class TravelChatRequest(BaseModel):
    """旅行助手聊天请求体"""

    message: str = Field(..., description="用户本轮输入")  # 用户本轮自然语言需求
    session_id: str = Field(default="default_session", description="会话 ID")  # 会话 ID
    previous_state: dict[str, Any] = Field(default_factory=dict, description="上一轮状态快照")  # 上一轮 Agent 状态
    top_k: int = Field(default=5, description="RAG 检索返回条数")  # RAG 检索数量


class TravelChatResponse(BaseModel):
    """旅行助手聊天响应体"""

    answer: str  # 最终回答
    data: dict[str, Any]  # 综合业务数据
    sources: list[dict[str, Any]]  # RAG 引用来源
    tool_calls: list[dict[str, Any]]  # 工具调用轨迹
    primary_intent: str  # 主意图
    task_list: list[dict[str, Any]]  # 多意图任务列表
    need_human_input: bool  # 是否需要用户补充信息
    human_question: str  # 需要追问用户的问题
    human_options: list[str]  # 给用户的可选项
    state_snapshot: dict[str, Any]  # 当前状态快照


@app.get("/health")
def health_check() -> dict[str, str]:
    """健康检查接口，用于确认后端服务是否正常启动"""

    return {
        "status": "ok",  # 服务状态
        "service": "TravelPilot-Agent",  # 服务名称
    }


@app.post("/travel/chat", response_model=TravelChatResponse)
def travel_chat(request: TravelChatRequest) -> TravelChatResponse:
    """旅行规划统一入口。

    当前阶段只是占位实现。
    后续我们会在这里接入 TravelGraph。
    """

    user_message = request.message  # 用户输入
    session_id = request.session_id  # 会话 ID
    previous_state = request.previous_state  # 上一轮状态
    top_k = request.top_k  # RAG 检索数量

    return TravelChatResponse(
        answer=f"TravelPilot 后端已收到你的请求：{user_message}",
        data={
            "itinerary": {},  # 行程方案
            "budget_result": {},  # 预算分析结果
            "foods": [],  # 美食推荐
            "attractions": [],  # 景点推荐
            "debug": {
                "session_id": session_id,  # 调试用会话 ID
                "previous_state": previous_state,  # 调试用上一轮状态
                "top_k": top_k,  # 调试用 RAG top_k
            },
        },
        sources=[],  # 当前还没有接入 RAG，所以为空
        tool_calls=[],  # 当前还没有接入工具，所以为空
        primary_intent="travel_planning",  # 暂时默认是旅行规划
        task_list=[],  # 当前还没有任务拆解
        need_human_input=False,  # 当前不需要用户补充
        human_question="",  # 当前没有追问问题
        human_options=[],  # 当前没有选项
        state_snapshot={},  # 当前没有状态快照
    )
