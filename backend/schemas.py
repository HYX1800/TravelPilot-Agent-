# backend/schemas.py

from typing import Any

from pydantic import BaseModel, Field


class TravelChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户本轮自然语言输入")
    session_id: str = Field(default="default_session", description="会话 ID")
    planning_mode: str = Field(default="standard", description="规划模式：quick / standard / deep")
    previous_state: dict[str, Any] = Field(default_factory=dict, description="上一轮状态快照")
    extra_inputs: dict[str, Any] = Field(default_factory=dict, description="前端结构化补充输入")
    include_debug: bool = Field(default=False, description="是否返回调试信息；默认关闭，避免把内部轨迹暴露给普通用户")


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    api_prefix: str
    llm_configured: bool = False
    embedding_configured: bool = False
    rag: dict[str, Any] = Field(default_factory=dict)


class TravelChatResponse(BaseModel):
    answer: str = Field(default="", description="面向用户的自然语言回答")
    data: dict[str, Any] = Field(default_factory=dict, description="前端展示所需结构化数据")

    primary_intent: str = Field(default="general_chat", description="主意图")
    task_list: list[dict[str, Any]] = Field(default_factory=list, description="任务拆解列表")

    need_human_input: bool = Field(default=False, description="是否需要用户补充或确认")
    human_question: str = Field(default="", description="追问用户的问题")
    human_options: list[str] = Field(default_factory=list, description="给用户的可选项")

    state_snapshot: dict[str, Any] = Field(default_factory=dict, description="前端下一轮请求要带回的状态快照")
    trace_id: str = Field(default="", description="本轮请求追踪 ID")
    error: str | None = Field(default=None, description="可读错误信息；正常时为 null")
    debug: dict[str, Any] = Field(default_factory=dict, description="可选调试信息；仅 include_debug=true 时返回")
