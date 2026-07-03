# backend/llm_client.py

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from backend.config import get_settings


class LLMClientError(RuntimeError):
    """统一表示 LLM 调用或解析失败，避免工具层直接暴露第三方 SDK 异常。"""


@dataclass(frozen=True)
class LLMCallResult:
    success: bool
    content: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    error: str = ""
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddingCallResult:
    success: bool
    embeddings: list[list[float]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    error: str = ""
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


def _looks_like_placeholder(value: str) -> bool:
    normalized_value = value.strip().lower()
    if not normalized_value:
        return True

    placeholder_keywords = [
        "请在这里填写",
        "your_api_key",
        "your-api-key",
        "replace_me",
        "sk-xxxx",
    ]
    return any(keyword in normalized_value for keyword in placeholder_keywords)


def is_llm_configured() -> bool:
    settings = get_settings()
    return all([
        not _looks_like_placeholder(settings.llm_api_key),
        not _looks_like_placeholder(settings.llm_base_url),
        not _looks_like_placeholder(settings.llm_model_name),
    ])


def is_embedding_configured() -> bool:
    settings = get_settings()
    return all([
        not _looks_like_placeholder(settings.llm_api_key),
        not _looks_like_placeholder(settings.llm_base_url),
        not _looks_like_placeholder(settings.embedding_model_name),
    ])


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON object。

    这里不能简单 json.loads(text)，因为真实模型偶尔会包一层 ```json。
    但我们也不能过度宽松到随意猜字段，所以只接受 JSON object。
    """

    content = text.strip()

    if not content:
        raise LLMClientError("模型返回为空，无法解析 JSON")

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.DOTALL)
    if fence_match:
        content = fence_match.group(1).strip()

    if not content.startswith("{"):
        first = content.find("{")
        last = content.rfind("}")
        if first >= 0 and last > first:
            content = content[first:last + 1]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"模型输出不是合法 JSON：{exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("模型输出必须是 JSON object")

    return parsed


def _get_openai_client():
    settings = get_settings()

    if not is_llm_configured():
        raise LLMClientError("LLM 未配置：请检查 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL_NAME")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMClientError("缺少 openai 依赖，请先执行：pip install -r requirements.txt") from exc

    return OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def call_json_llm(
        *,
        system_prompt: str,
        user_payload: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
) -> LLMCallResult:
    """调用 OpenAI-compatible Chat Completions，并把结果解析为 JSON object。"""

    start_time = perf_counter()
    settings = get_settings()

    if not is_llm_configured():
        return LLMCallResult(
            success=False,
            elapsed_ms=0.0,
            error="LLM 未配置，本次使用规则兜底",
            model=settings.llm_model_name,
        )

    try:
        client = _get_openai_client()

        completion = client.chat.completions.create(
            model=settings.llm_model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            temperature=settings.llm_temperature if temperature is None else temperature,
            max_tokens=settings.llm_max_tokens if max_tokens is None else max_tokens,
            response_format={"type": "json_object"},
        )

        content = completion.choices[0].message.content or ""
        data = extract_json_object(content)
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        usage_obj = getattr(completion, "usage", None)
        usage = usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else {}

        return LLMCallResult(
            success=True,
            content=content,
            data=data,
            elapsed_ms=elapsed_ms,
            error="",
            model=settings.llm_model_name,
            usage=usage,
        )

    except Exception as exc:
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
        return LLMCallResult(
            success=False,
            elapsed_ms=elapsed_ms,
            error=str(exc),
            model=settings.llm_model_name,
        )


def call_embeddings(texts: list[str]) -> EmbeddingCallResult:
    """调用 OpenAI-compatible Embeddings 接口。

    这里和 call_json_llm 使用同一套 API Key/Base URL，便于对接通义千问
    OpenAI-compatible API。调用失败时不抛异常，而是返回 success=False，
    让 RAG 服务自动回退到关键词检索。
    """

    start_time = perf_counter()
    settings = get_settings()

    clean_texts = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
    if not clean_texts:
        return EmbeddingCallResult(
            success=False,
            elapsed_ms=0.0,
            error="Embedding 输入为空",
            model=settings.embedding_model_name,
        )

    if not is_embedding_configured():
        return EmbeddingCallResult(
            success=False,
            elapsed_ms=0.0,
            error="Embedding 未配置，本次使用关键词检索兜底",
            model=settings.embedding_model_name,
        )

    try:
        client = _get_openai_client()

        response = client.embeddings.create(
            model=settings.embedding_model_name,
            input=clean_texts,
        )

        embeddings = [list(item.embedding) for item in response.data]
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)

        usage_obj = getattr(response, "usage", None)
        usage = usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else {}

        return EmbeddingCallResult(
            success=True,
            embeddings=embeddings,
            elapsed_ms=elapsed_ms,
            error="",
            model=settings.embedding_model_name,
            usage=usage,
        )

    except Exception as exc:
        elapsed_ms = round((perf_counter() - start_time) * 1000, 2)
        return EmbeddingCallResult(
            success=False,
            elapsed_ms=elapsed_ms,
            error=str(exc),
            model=settings.embedding_model_name,
        )
