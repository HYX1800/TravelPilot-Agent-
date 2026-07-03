# backend/main.py

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import get_settings
from backend.llm_client import is_embedding_configured, is_llm_configured
from backend.rag.vectorstore import get_vectorstore_status
from backend.schemas import HealthResponse, TravelChatRequest, TravelChatResponse
from backend.travel_graph import run_travel_agent
from backend.travel_state import TravelAgentState, create_initial_state


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_debug_payload(state: TravelAgentState) -> dict:
    """构造仅供开发联调用的安全调试摘要。

    注意：这里不返回完整 raw_sources 内容，避免把过长 chunk 或内部细节默认暴露。
    """

    return {
        "trace_id": state.get("trace_id", ""),
        "node_logs": state.get("node_logs", []),
        "tool_calls": state.get("tool_calls", []),
        "raw_source_count": len(state.get("raw_sources", [])),
        "raw_source_previews": [
            {
                "source": item.get("source", ""),
                "chunk_index": item.get("chunk_index"),
                "score": item.get("score"),
                "metadata": item.get("metadata", {}),
            }
            for item in state.get("raw_sources", [])[:5]
            if isinstance(item, dict)
        ],
    }


def build_travel_chat_response(state: TravelAgentState, *, include_debug: bool = False) -> TravelChatResponse:
    """把 Graph 最终 State 转成对外 API 响应。"""

    return TravelChatResponse(
        answer=state.get("final_answer", ""),
        data=state.get("data", {}),
        primary_intent=state.get("primary_intent", "general_chat"),
        task_list=state.get("task_list", []),
        need_human_input=state.get("need_human_input", False),
        human_question=state.get("human_question", ""),
        human_options=state.get("human_options", []),
        state_snapshot=state.get("state_snapshot", {}),
        trace_id=state.get("trace_id", ""),
        error=state.get("error"),
        debug=_build_debug_payload(state) if include_debug else {},
    )


def build_health_response() -> HealthResponse:
    """返回轻量健康状态。

    注意：这里不触发真实 LLM、Embedding 或 Chroma collection.count()，
    避免健康检查本身变成慢接口。
    """

    rag_status = get_vectorstore_status(check_collection=False)

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        api_prefix=settings.api_prefix,
        llm_configured=is_llm_configured(),
        embedding_configured=is_embedding_configured(),
        rag=rag_status,
    )




@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """把请求校验错误转成更适合前端展示的结构。"""

    return JSONResponse(
        status_code=422,
        content={
            "error": "request_validation_error",
            "message": "请求参数校验失败，请检查 message、planning_mode、previous_state 或 extra_inputs。",
            "detail": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """兜底异常处理，避免把后端堆栈直接暴露给前端。"""

    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "后端处理请求时出现未知错误，请查看服务端日志或根据 trace_id 排查。",
        },
    )

@app.get("/health", response_model=HealthResponse)
def legacy_health_check() -> HealthResponse:
    return build_health_response()


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return build_health_response()


@app.post(f"{settings.api_prefix}/travel/chat", response_model=TravelChatResponse)
def travel_chat(request: TravelChatRequest) -> TravelChatResponse:
    initial_state = create_initial_state(
        message=request.message,
        session_id=request.session_id,
        planning_mode=request.planning_mode,
        previous_state=request.previous_state,
        extra_inputs=request.extra_inputs,
    )

    final_state = run_travel_agent(initial_state)

    return build_travel_chat_response(final_state, include_debug=request.include_debug)
