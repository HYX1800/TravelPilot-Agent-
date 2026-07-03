# backend/config.py

from copy import deepcopy
from dataclasses import dataclass
from os import getenv
from typing import Any, Literal

from dotenv import load_dotenv


load_dotenv()


PlanningMode = Literal["quick", "standard", "deep"]

DEFAULT_PLANNING_MODE: PlanningMode = "standard"


def _get_float_env(name: str, default: float) -> float:
    raw_value = getenv(name)
    if raw_value in [None, ""]:
        return default

    try:
        return float(raw_value)
    except ValueError:
        return default


def _get_int_env(name: str, default: int) -> int:
    raw_value = getenv(name)
    if raw_value in [None, ""]:
        return default

    try:
        return int(raw_value)
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool) -> bool:
    raw_value = getenv(name)
    if raw_value in [None, ""]:
        return default

    normalized_value = raw_value.strip().lower()
    if normalized_value in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized_value in {"0", "false", "no", "n", "off"}:
        return False

    return default



PLAN_MODE_CONFIG: dict[PlanningMode, dict[str, Any]] = {
    "quick": {
        "top_k": 3,
        "enable_budget_check": True,
        "enable_transport_suggest": False,
        "enable_alternative_plan": False,
        "answer_detail_level": "brief",
    },
    "standard": {
        "top_k": 5,
        "enable_budget_check": True,
        "enable_transport_suggest": True,
        "enable_alternative_plan": False,
        "answer_detail_level": "normal",
    },
    "deep": {
        "top_k": 8,
        "enable_budget_check": True,
        "enable_transport_suggest": True,
        "enable_alternative_plan": True,
        "answer_detail_level": "detailed",
    },
}


@dataclass(frozen=True)
class AppSettings:
    app_name: str
    app_version: str
    api_prefix: str

    llm_api_key: str
    llm_base_url: str
    llm_model_name: str
    llm_timeout_seconds: float
    llm_max_retries: int
    llm_temperature: float
    llm_max_tokens: int

    embedding_model_name: str
    chroma_persist_dir: str
    chroma_collection_name: str
    rag_retrieval_mode: str
    rag_auto_build_index: bool


def get_settings() -> AppSettings:
    return AppSettings(
        app_name=getenv("APP_NAME", "TravelPilot-Agent"),
        app_version=getenv("APP_VERSION", "0.4.0"),
        api_prefix=getenv("API_PREFIX", "/api/v1"),
        llm_api_key=getenv("LLM_API_KEY") or getenv("DASHSCOPE_API_KEY", ""),
        llm_base_url=getenv("LLM_BASE_URL") or getenv("QWEN_BASE_URL", ""),
        llm_model_name=getenv("LLM_MODEL_NAME") or getenv("QWEN_MODEL", "qwen-plus"),
        llm_timeout_seconds=_get_float_env("LLM_TIMEOUT_SECONDS", 30.0),
        llm_max_retries=_get_int_env("LLM_MAX_RETRIES", 1),
        llm_temperature=_get_float_env("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_get_int_env("LLM_MAX_TOKENS", 1200),
        embedding_model_name=getenv("EMBEDDING_MODEL_NAME", "text-embedding-v3"),
        chroma_persist_dir=getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
        chroma_collection_name=getenv("CHROMA_COLLECTION_NAME", "travel_knowledge"),
        rag_retrieval_mode=getenv("RAG_RETRIEVAL_MODE", "hybrid").strip().lower(),
        rag_auto_build_index=_get_bool_env("RAG_AUTO_BUILD_INDEX", True),
    )


def normalize_planning_mode(value: str | None) -> PlanningMode:
    if value in PLAN_MODE_CONFIG:
        return value  # type: ignore[return-value]

    return DEFAULT_PLANNING_MODE


def get_plan_mode_config(planning_mode: str | None) -> dict[str, Any]:
    normalized_mode = normalize_planning_mode(planning_mode)
    return deepcopy(PLAN_MODE_CONFIG[normalized_mode])
