# backend/rag/service.py

from __future__ import annotations

import re
from typing import Any

from backend.config import get_settings
from backend.rag.document_loader import load_markdown_documents
from backend.rag.vectorstore import search_vector_knowledge


DESTINATION_ALIAS = {
    "杭州": ["杭州", "西湖", "灵隐寺", "飞来峰", "龙井", "九溪", "运河", "杭帮菜", "片儿川"],
    "成都": ["成都", "宽窄巷子", "锦里", "春熙路", "太古里", "人民公园", "熊猫", "火锅", "串串"],
    "上海": ["上海", "外滩", "陆家嘴", "豫园", "南京路", "武康路", "迪士尼", "小笼", "生煎"],
    "苏州": ["苏州", "拙政园", "狮子林", "平江路", "山塘街", "苏帮菜", "园林"],
}


INTEREST_KEYWORDS = {
    "nature": ["自然", "风景", "山水", "湖", "茶园", "九溪", "公园", "湿地"],
    "food": ["美食", "小吃", "餐饮", "杭帮菜", "片儿川", "东坡肉", "龙井虾仁", "火锅", "串串", "小笼", "生煎"],
    "culture": ["文化", "历史", "寺", "博物馆", "古迹", "祈福", "园林", "街区"],
    "history": ["历史", "博物馆", "古迹", "老街", "园林", "寺庙"],
    "shopping": ["购物", "商场", "街区", "步行街", "太古里", "南京路"],
    "relaxation": ["轻松", "慢节奏", "休闲", "散步", "咖啡", "茶馆"],
}


QUESTION_FOCUS_KEYWORDS = {
    "duration": ["多久", "多长时间", "安排多久", "半天", "一天", "几小时", "时长", "够吗"],
    "food": ["美食", "小吃", "吃什么", "餐厅", "菜", "火锅", "小笼", "生煎", "片儿川"],
    "transport": ["怎么去", "交通", "高铁", "地铁", "公交", "打车", "机场", "火车站", "路线"],
    "budget": ["预算", "够不够", "花费", "费用", "多少钱", "省钱", "价格"],
    "family": ["亲子", "孩子", "老人", "家庭", "父母", "推车"],
    "crowd": ["人多", "排队", "避开", "节假日", "周末", "拥挤"],
    "attraction": ["景点", "值得", "推荐", "适合", "怎么玩", "路线", "开放", "门票"],
}


FOCUS_CATEGORY_BOOST = {
    "food": {"foods": 3.0, "destinations": 0.5},
    "transport": {"transport": 3.0, "destinations": 0.5},
    "budget": {"budget": 3.0, "destinations": 0.5},
    "duration": {"destinations": 2.0, "transport": 0.5},
    "family": {"destinations": 1.5, "transport": 0.5},
    "crowd": {"destinations": 1.5, "transport": 0.5},
    "attraction": {"destinations": 2.0},
}


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys([value for value in values if value]))


def _extract_query_terms_from_text(text: str) -> list[str]:
    terms: list[str] = []
    if not text:
        return terms

    for focus_terms in QUESTION_FOCUS_KEYWORDS.values():
        for term in focus_terms:
            if term in text:
                terms.append(term)

    # 这里保留少量常见专名。MVP 阶段不做复杂中文分词，避免额外依赖。
    named_terms = [
        "西湖", "灵隐寺", "飞来峰", "龙井", "九溪", "运河",
        "宽窄巷子", "锦里", "熊猫", "春熙路", "太古里", "人民公园",
        "外滩", "陆家嘴", "豫园", "南京路", "武康路", "迪士尼",
        "拙政园", "狮子林", "平江路", "山塘街",
    ]
    for term in named_terms:
        if term in text:
            terms.append(term)

    # 抽取 2-6 个连续中文字符作为弱关键词，帮助关键词检索覆盖自然问法。
    # 这不是成熟分词，只是低成本召回增强，所以权重会在评分里保持较低。
    for chunk in re.findall(r"[\u4e00-\u9fa5]{2,6}", text):
        if chunk not in {"什么", "怎么", "比较", "可以", "一下", "旅行", "旅游", "安排"}:
            terms.append(chunk)

    return _dedupe(terms)


def _infer_query_focus(query_text: str, preferences: dict[str, Any] | None = None) -> str:
    preferences = preferences or {}
    for focus, keywords in QUESTION_FOCUS_KEYWORDS.items():
        if any(keyword in query_text for keyword in keywords):
            return focus

    interests = preferences.get("interests", [])
    if isinstance(interests, list):
        if "food" in interests:
            return "food"
        if "culture" in interests or "history" in interests:
            return "attraction"

    return "general"


def _build_query_terms(
        destination: str,
        preferences: dict[str, Any] | None = None,
        question_text: str = "",
) -> list[str]:
    terms: list[str] = []

    if destination:
        terms.append(destination)
        terms.extend(DESTINATION_ALIAS.get(destination, []))

    preferences = preferences or {}

    interests = preferences.get("interests", [])
    if isinstance(interests, list):
        for interest in interests:
            terms.extend(INTEREST_KEYWORDS.get(str(interest), []))

    pace = preferences.get("pace")
    if pace == "relaxed":
        terms.extend(["轻松", "慢节奏", "舒适", "不赶"])
    elif pace == "intensive":
        terms.extend(["紧凑", "打卡", "多景点"])

    relationship = preferences.get("relationship")
    if relationship == "couple":
        terms.extend(["情侣", "散步", "拍照"])
    elif relationship == "family":
        terms.extend(["家庭", "亲子", "老人", "孩子"])

    terms.extend(_extract_query_terms_from_text(question_text))

    return _dedupe(terms)


def _build_query_text(
        destination: str,
        preferences: dict[str, Any] | None,
        query_terms: list[str],
        question_text: str = "",
) -> str:
    """构造向量检索 query。

    关键词检索更关心“词是否出现”，向量检索更关心“语义是否接近”。
    所以这里把目的地、用户问题、兴趣、节奏、人群组合成一段短文本。
    """

    preferences = preferences or {}
    interests = preferences.get("interests", [])
    pace = preferences.get("pace", "")
    relationship = preferences.get("relationship", "")
    focus = _infer_query_focus(question_text, preferences)

    parts = [
        f"用户问题：{question_text}" if question_text else "",
        f"目的地：{destination}" if destination else "",
        f"问题焦点：{focus}" if focus else "",
        f"兴趣偏好：{'、'.join(map(str, interests))}" if isinstance(interests, list) and interests else "",
        f"旅行节奏：{pace}" if pace else "",
        f"出行关系：{relationship}" if relationship else "",
        "检索内容：目的地介绍、景点时长、人群适配、美食、交通、预算和行程建议",
        f"相关关键词：{'、'.join(query_terms)}" if query_terms else "",
    ]

    return "\n".join(part for part in parts if part).strip()


def _score_document(
        document: dict[str, Any],
        query_terms: list[str],
        destination: str,
        question_text: str = "",
        query_focus: str = "general",
) -> float:
    content = document.get("content", "")
    source = document.get("source", "")
    metadata_destination = document.get("destination", "")
    category = str(document.get("category", ""))

    score = 0.0

    for term in query_terms:
        if term in content:
            score += 2.0
        if term in source:
            score += 1.0

    if question_text:
        for term in _extract_query_terms_from_text(question_text):
            if term in content:
                score += 1.5

    if destination:
        if destination in content:
            score += 3.0
        if destination.lower() in str(metadata_destination).lower():
            score += 1.0

    score += FOCUS_CATEGORY_BOOST.get(query_focus, {}).get(category, 0.0)

    return score


def _keyword_search(
        *,
        destination: str,
        query_terms: list[str],
        top_k: int,
        question_text: str = "",
        query_focus: str = "general",
) -> list[dict[str, Any]]:
    documents = load_markdown_documents()

    scored_documents: list[dict[str, Any]] = []

    for document in documents:
        content = str(document.get("content", ""))
        source = str(document.get("source", ""))
        metadata_destination = str(document.get("destination", ""))

        # 如果用户给了目的地，但本地资料完全没有该目的地，不能只因为“景点/预算”等泛词命中其他城市。
        if destination and destination not in content and destination not in source and destination.lower() not in metadata_destination.lower():
            continue

        score = _score_document(
            document=document,
            query_terms=query_terms,
            destination=destination,
            question_text=question_text,
            query_focus=query_focus,
        )

        if score <= 0:
            continue

        scored_documents.append(
            {
                "document": document,
                "score": score,
                "retrieval_mode": "keyword",
            }
        )

    scored_documents.sort(key=lambda item: item["score"], reverse=True)
    return scored_documents[:top_k]


def _build_rag_context(scored_documents: list[dict[str, Any]]) -> str:
    if not scored_documents:
        return ""

    context_parts: list[str] = []

    for index, item in enumerate(scored_documents, start=1):
        document = item["document"]
        content = document.get("content", "").strip()
        source_label = document.get("source_label", "")
        retrieval_mode = item.get("retrieval_mode", "keyword")

        context_parts.append(
            f"[资料 {index}] 来源：{source_label}｜检索方式：{retrieval_mode}\n{content}"
        )

    return "\n\n---\n\n".join(context_parts)


def _build_raw_sources(scored_documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw_sources: list[dict[str, Any]] = []

    for item in scored_documents:
        document = item["document"]
        content = document.get("content", "")
        score = item.get("score", 0.0)

        raw_sources.append(
            {
                "source": document.get("source", ""),
                "source_label": document.get("source_label", ""),
                "chunk_index": document.get("chunk_index", 0),
                "content_preview": content[:180],
                "score": round(float(score), 4),
                "metadata": {
                    "category": document.get("category", ""),
                    "destination": document.get("destination", ""),
                    "retrieval_mode": item.get("retrieval_mode", "keyword"),
                    "distance": item.get("distance"),
                },
            }
        )

    return raw_sources


def _category_label(category: str) -> str:
    return {
        "destinations": "目的地与景点",
        "foods": "美食",
        "transport": "交通",
        "budget": "预算",
    }.get(category, "旅行资料")


def _build_reference_summaries(
        scored_documents: list[dict[str, Any]],
        destination: str,
        query_focus: str = "general",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []

    for item in scored_documents[:3]:
        document = item["document"]
        content = document.get("content", "").replace("\n", " ")
        source_label = document.get("source_label", "")
        retrieval_mode = item.get("retrieval_mode", "keyword")
        category = str(document.get("category", ""))
        score = item.get("score")

        summary = content[:180]
        if len(content) > 180:
            summary += "..."

        title = f"{destination or '目的地'}{_category_label(category)}参考"

        summaries.append(
            {
                "title": title,
                "summary": summary,
                "source_label": f"本地旅行知识库 · {source_label} · {retrieval_mode}",
                "uncertainty": "本地资料适合做规划参考，开放时间、实时价格、排队情况和交通班次需要出行前再次确认。",
                "category": category or "general",
                "category_label": _category_label(category),
                "retrieval_mode": retrieval_mode,
                "query_focus": query_focus,
                "score": score,
            }
        )

    return summaries


def _normalize_retrieval_mode(value: str) -> str:
    if value in {"keyword", "vector", "hybrid"}:
        return value
    return "hybrid"


def search_travel_knowledge(
        destination: str,
        preferences: dict[str, Any] | None = None,
        top_k: int = 5,
        question_text: str = "",
) -> dict[str, Any]:
    """检索本地旅行知识库。

    当前支持：
    - keyword：Markdown 关键词评分；
    - vector：Chroma + Embedding，失败时保留诊断信息；
    - hybrid：优先向量，失败或无命中时回退关键词。

    对外始终返回 rag_context、raw_sources、reference_summaries。
    """

    settings = get_settings()
    retrieval_mode = _normalize_retrieval_mode(settings.rag_retrieval_mode)
    query_focus = _infer_query_focus(question_text, preferences)
    query_terms = _build_query_terms(destination, preferences, question_text)
    semantic_query_text = _build_query_text(destination, preferences, query_terms, question_text)

    vector_error = ""
    index_status: dict[str, Any] = {}
    top_documents: list[dict[str, Any]] = []
    actual_retrieval_mode = retrieval_mode

    if retrieval_mode in {"vector", "hybrid"}:
        vector_result = search_vector_knowledge(
            query_text=semantic_query_text,
            top_k=top_k,
        )
        index_status = {
            "indexed_count": vector_result.get("indexed_count", 0),
            "success": vector_result.get("success", False),
        }

        if vector_result.get("success") and vector_result.get("scored_documents"):
            top_documents = vector_result.get("scored_documents", [])[:top_k]
            actual_retrieval_mode = "vector"
        else:
            vector_error = vector_result.get("error", "向量检索没有命中")

    if not top_documents and retrieval_mode in {"keyword", "hybrid", "vector"}:
        top_documents = _keyword_search(
            destination=destination,
            query_terms=query_terms,
            top_k=top_k,
            question_text=question_text,
            query_focus=query_focus,
        )
        actual_retrieval_mode = "keyword_fallback" if vector_error else "keyword"

    return {
        "rag_context": _build_rag_context(top_documents),
        "raw_sources": _build_raw_sources(top_documents),
        "reference_summaries": _build_reference_summaries(top_documents, destination, query_focus=query_focus),
        "hit_count": len(top_documents),
        "query_terms": query_terms,
        "query_text": semantic_query_text,
        "query_focus": query_focus,
        "retrieval_mode": actual_retrieval_mode,
        "configured_retrieval_mode": retrieval_mode,
        "vector_error": vector_error,
        "index_status": index_status,
    }
